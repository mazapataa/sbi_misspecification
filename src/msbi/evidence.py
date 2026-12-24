"""Evidence tables for H1 / DP1 from the WP1 runs (M2): gamma^2 and gamma^2_M against the 130 / 280 requirements,
and the two H1 clauses. Reads the thresholds from configs/thresholds.yaml; never touches the sealed held-out files."""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from msbi import geometry, io

ROOT = Path(__file__).resolve().parents[2]
BARYON_LIKE = ["S1", "S2", "S3", "S4", "S5"]
GAMMA2 = geometry.METRICS.index("gamma2")


def thresholds():
    t = yaml.safe_load((ROOT / "configs" / "thresholds.yaml").read_text())
    return t["gamma2_req"]["beta_0.5"], t["gamma2_req"]["beta_0.9"]


def load_wp1(root=ROOT / "results", experiment="wp1"):
    """Concatenated result table and the bootstrap replicates {(field, N): {summary: (B, n_profiles, n_metrics)}}."""
    tabs, boots, profiles = [], {}, None
    for d in io.list_runs(root, experiment):
        r = io.load_run(d)
        tabs.append(r.table)
        profiles = r.config["profiles"]
        boots[(r.config["field"], r.config["N"])] = {k[5:]: v for k, v in r.arrays.items() if k.startswith("boot_")}
    return pd.concat(tabs, ignore_index=True), boots, profiles


def dp1_table(df):
    """One row per (field, summary, N): the baryon-like profile with the largest gamma^2 and the one with the largest
    gamma^2_M, with 95% bootstrap intervals, and where they sit relative to the 130 and 280 requirements."""
    req130, req280 = thresholds()
    rows = []
    for (f, summ, N), g in df[df.profile.isin(BARYON_LIKE)].groupby(["field", "summary", "N"]):
        a, m = g.loc[g.gamma2.idxmax()], g.loc[g.gamma2_M.idxmax()]
        rows.append(dict(field=f, summary=summ, N=N, profile=a.profile, gamma2=a.gamma2, gamma2_lo=a.gamma2_lo, gamma2_hi=a.gamma2_hi,
                         profile_M=m.profile, gamma2_M=m.gamma2_M, gamma2_M_lo=m.gamma2_M_lo, gamma2_M_hi=m.gamma2_M_hi,
                         hi_over_130=a.gamma2_hi / req130, reaches_130=bool(a.gamma2 >= req130), reaches_280=bool(a.gamma2 >= req280)))
    return pd.DataFrame(rows)


def _ci(x):
    x = x[np.isfinite(x)]
    return tuple(np.percentile(x, [2.5, 97.5])) if len(x) else (np.nan, np.nan)


def hos_over_ps(df, boots, profiles, field="lognormal"):
    """gamma^2(summary) / gamma^2(PS) per baryon-like profile and area, with paired bootstrap intervals (H1, clause 2)."""
    rows = []
    for (f, N), b in boots.items():
        if f != field:
            continue
        for summ in ("peaks", "l1"):
            for p in BARYON_LIKE:
                i = profiles.index(p)
                num, den = b[summ][:, i, GAMMA2], b["ps"][:, i, GAMMA2]
                g = df[(df.field == f) & (df.N == N) & (df.profile == p)].set_index("summary").gamma2
                lo, hi = _ci(num / den)
                rows.append(dict(field=f, N=N, profile=p, summary=summ, ratio=g[summ] / g["ps"], ratio_lo=lo, ratio_hi=hi))
    return pd.DataFrame(rows)


def area_dependence(df, boots, profiles, field, summary="ps"):
    """max_N gamma^2 / min_N gamma^2 per baryon-like profile (H1 falsifies if this exceeds 2 for lognormal PS); the
    interval pairs replicate r of every area (areas use independent seeds, so any pairing is valid)."""
    Ns = sorted(N for (f, N) in boots if f == field)
    rows = []
    for p in BARYON_LIKE:
        i = profiles.index(p)
        rep = np.stack([boots[(field, N)][summary][:, i, GAMMA2] for N in Ns], axis=1)
        pt = np.array([df[(df.field == field) & (df.N == N) & (df.summary == summary) & (df.profile == p)].gamma2.iloc[0] for N in Ns])
        lo, hi = _ci(rep.max(1) / rep.min(1))
        rows.append(dict(field=field, summary=summary, profile=p, ratio=pt.max() / pt.min(), ratio_lo=lo, ratio_hi=hi,
                         argmax_N=Ns[int(pt.argmax())], argmin_N=Ns[int(pt.argmin())]))
    return pd.DataFrame(rows)


def area_decomposition(df_phys, boots_phys, df_ctrl, boots_ctrl, profiles):
    """gamma^2(physical scan) / gamma^2(controlled scan) per field, summary, N and baryon-like profile, with intervals from
    the paired bootstrap replicates (the two scans share the seeds and the resampled indices). It separates pure mode
    counting (the controlled scan) from the effect of the moving cutoff and of large-scale power on small scales."""
    rows = []
    for (f, N), bp in boots_phys.items():
        bc = boots_ctrl.get((f, N))
        if bc is None:
            continue
        for summ in ("ps", "peaks", "l1"):
            for p in BARYON_LIKE:
                i = profiles.index(p)
                a = df_phys[(df_phys.field == f) & (df_phys.N == N) & (df_phys.summary == summ) & (df_phys.profile == p)].gamma2.iloc[0]
                c = df_ctrl[(df_ctrl.field == f) & (df_ctrl.N == N) & (df_ctrl.summary == summ) & (df_ctrl.profile == p)].gamma2.iloc[0]
                lo, hi = _ci(bp[summ][:, i, GAMMA2] / bc[summ][:, i, GAMMA2])
                rows.append(dict(field=f, summary=summ, N=N, profile=p, gamma2_phys=a, gamma2_ctrl=c, ratio=a / c, ratio_lo=lo, ratio_hi=hi))
    return pd.DataFrame(rows)


def corrected_area_falsifier(df, boots, profiles, field="lognormal", summary="ps", factor=2.0):
    """H1's corrected area clause (M2c, pre-registered): fails if the PS gamma^2 of any of S1-S5 on `field` varies by more
    than `factor` across N in the controlled scan. One row per profile; `fails` is the point-estimate ratio > factor."""
    t = area_dependence(df, boots, profiles, field, summary)
    t["fails"] = t.ratio > factor
    return t


def lambda_beta_chi2(dof, alpha, beta):
    """Noncentrality for power beta of a chi^2(dof) test at level alpha (the 130 / 280 thresholds are dof = 18)."""
    from scipy import optimize, stats
    crit = stats.chi2.ppf(1 - alpha, dof)
    return optimize.brentq(lambda lam: stats.ncx2.sf(crit, dof, lam) - beta, 1e-6, 500.0)


def lambda_beta_mc(s_null, mu0, J, Cinv, u, betas=(0.5, 0.9), alpha=0.05, lam_max=None, n_grid=400):
    """Monte Carlo noncentrality for power beta of the linearised GoF test T = r^T Q r (Q projects out the fitted
    parameters), calibrated on null replicates `s_null` (R, d) of the summary at the fiducial. The alternative adds a
    shift m u along `u` (a Delta_perp) to every replicate, with m chosen so that lambda = m^2 u^T Q u; power is averaged
    over +u and -u. The null is not assumed to be chi^2."""
    F = J.T @ Cinv @ J
    Q = Cinv - Cinv @ J @ np.linalg.solve(F, J.T @ Cinv)
    r = np.asarray(s_null) - mu0
    T0 = np.einsum("ni,ij,nj->n", r, Q, r)
    crit = np.quantile(T0, 1 - alpha)
    lam_u = float(u @ Q @ u)
    a = r @ (Q @ u)
    lam_max = lam_max or 6.0 * max(lambda_beta_chi2(max(len(mu0) - J.shape[1], 1), alpha, max(betas)), 1.0)
    grid = np.linspace(0.0, lam_max, n_grid)
    m = np.sqrt(grid / lam_u)
    power = 0.5 * ((T0[None] + 2 * m[:, None] * a[None] + grid[:, None] > crit).mean(1)
                   + (T0[None] - 2 * m[:, None] * a[None] + grid[:, None] > crit).mean(1))
    power = np.maximum.accumulate(power)
    return {b: float(np.interp(b, power, grid)) for b in betas}


def dp1_mc_table(df, experiment="wp1", null_experiment="gofnull", root=ROOT / "results"):
    """The DP1 table with lambda_beta calibrated on the Monte Carlo null instead of a chi^2(18) distribution.

    For each (field, summary, N): the baryon-like profile with the largest gamma^2; the Monte Carlo noncentrality for power
    0.5 and 0.9 along that profile's Delta_perp (20,000 fiducial replicates of the summary, linearised GoF statistic with
    the fitted parameters projected out); the requirements lambda_beta / b_tol^2; and, for reference, the chi^2(d_eff - 2)
    values. The original 130 / 280 are the chi^2(18) values.
    """
    import yaml
    b_tol = yaml.safe_load((ROOT / "configs" / "thresholds.yaml").read_text())["b_tol"]
    nulls = {}
    for d in io.list_runs(root, null_experiment):
        r = io.load_run(d)
        if r.config["base_experiment"] == experiment:
            nulls[(r.config["field"], r.config["N"])] = r
    rows = []
    for d in io.list_runs(root, experiment):
        r = io.load_run(d)
        f, N = r.config["field"], r.config["N"]
        at = {n: i for i, n in enumerate(r.meta["settings"])}
        h = np.asarray(r.config["h"], float)
        for summ in ("ps", "peaks", "l1"):
            a = r.arrays[summ]
            s_fid = a[at["fid"]]
            s_pm = np.stack([np.stack([a[at[f"p{i}-"]], a[at[f"p{i}+"]]]) for i in range(2)])
            keep, J, Cinv = geometry._prepare(s_fid, s_pm, h, np.arange(len(s_fid)))
            sub = df[(df.field == f) & (df.N == N) & (df.summary == summ) & df.profile.isin(BARYON_LIKE)]
            p = sub.loc[sub.gamma2.idxmax()]
            perp = geometry.perp_direction(J, Cinv, (a[at[p.profile]] - s_fid).mean(0)[keep])
            lam = lambda_beta_mc(nulls[(f, N)].arrays[f"null_{summ}"][:, keep], s_fid.mean(0)[keep], J, Cinv, perp)
            dof = int(keep.sum()) - 2
            chi = {b: lambda_beta_chi2(dof, 0.05, b) for b in (0.5, 0.9)}
            rows.append(dict(field=f, summary=summ, N=N, profile=p.profile, d_eff=int(keep.sum()), gamma2=p.gamma2, gamma2_hi=p.gamma2_hi,
                             req130_mc=lam[0.5] / b_tol**2, req280_mc=lam[0.9] / b_tol**2,
                             req130_chi2=chi[0.5] / b_tol**2, req280_chi2=chi[0.9] / b_tol**2,
                             hi_over_req130_mc=p.gamma2_hi / (lam[0.5] / b_tol**2)))
    return pd.DataFrame(rows).sort_values(["field", "summary", "N"]).reset_index(drop=True)


def area_scaling_table(df, n_modes, summaries=("ps", "l1"), profiles=BARYON_LIKE):
    """Which component drives the area dependence of gamma^2 = lambda / b^2 = (lambda/n) / (b^2/n).

    Per (field, summary, profile, N): b = max_k |b_k|, b/sqrt(n) and lambda/n normalised to the smallest N, the gamma^2 ratio
    to the smallest N (identically lambda/n ratio over (b/sqrt(n))^2 ratio), and the `driver`: 'lambda' if |ln(lambda/n ratio)|
    exceeds |2 ln(b/sqrt(n) ratio)|, else 'b'. n_modes maps N to the number of independent modes in the analysis range."""
    rows = []
    sel = df[df.summary.isin(summaries) & df.profile.isin(profiles)]
    for (f, s, p), g in sel.groupby(["field", "summary", "profile"]):
        g = g.sort_values("N")
        b = np.maximum(g.b_lnA.abs(), g.b_n.abs()).to_numpy()
        n = np.array([n_modes[N] for N in g.N])
        br, lr = b / np.sqrt(n), g.lam.to_numpy() / n
        br, lr = br / br[0], lr / lr[0]
        for i, N in enumerate(g.N):
            rows.append(dict(field=f, summary=s, profile=p, N=int(N), b=b[i], b_over_sqrtn=br[i], lam_over_n=lr[i],
                             gamma2_ratio=g.gamma2.iloc[i] / g.gamma2.iloc[0],
                             driver="lambda" if abs(np.log(lr[i])) > abs(2 * np.log(br[i])) else "b"))
    return pd.DataFrame(rows)


def gls_quadratic_form(J, Cinv):
    """Q = C^-1 - C^-1 J (J^T C^-1 J)^-1 J^T C^-1: the linearised goodness-of-fit form with the fitted parameters projected out."""
    return Cinv - Cinv @ J @ np.linalg.solve(J.T @ Cinv @ J, J.T @ Cinv)


def gls_statistic(s, mu0, Q):
    r = np.asarray(s) - mu0
    return np.einsum("ni,ij,nj->n", r, Q, r)


def amplitude_for_bias(profile_name, modes, target=0.3, L=None, kmax=5.0):
    """Amplitude multiplier m such that the exact max_k |b_k| of the profile (per-mode lattice, pseudo-true) equals `target`."""
    from scipy import optimize
    from msbi import discrepancy

    def b(m):
        prof = discrepancy.make_o1(L, kmax, "S5", m, bins=modes) if profile_name == "O1" else discrepancy.get(profile_name, m)
        return float(np.abs(geometry.analyze(prof, modes).b_exact).max()) - target
    hi = 1.0
    with np.errstate(invalid="ignore"):  # a suppression profile is only defined while 1 - m f S2 > 0
        while np.isfinite(b(hi)) and b(hi) < 0:
            hi *= 1.5
    if not np.isfinite(b(hi)):
        raise ValueError(f"max |b| = {target} is not reachable by scaling {profile_name}")
    return optimize.brentq(b, 1e-4, hi, xtol=1e-10)
