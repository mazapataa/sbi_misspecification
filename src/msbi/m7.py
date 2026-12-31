"""M7 Part A (CLAUDE.md sec. 3k): remedy comparison on the field testbeds. Library only; the run is scripts/run_m7_dev.py.

Remedies: none (the base NPE ensemble), widen (NPEs retrained on the 3x box), template-corrected (x_obs - Delta_K from K paired
runs at a reference theta, then the unchanged base ensemble). Everything is expressed in the NPE's input space (log summary).
Never reads the sealed held-out files.
"""
import numpy as np
import scipy.fft as sfft
import torch

from msbi import fields, simulate, summaries

PROFILES_D1 = ("S1", "S2", "S3", "S4", "T1")


def summaries_at(field, N, cfg, thetas, tag, summary, profile=None, amp=1.0, spec=None):
    """Log summary (n, d) of one map per row of `thetas`, with an optional discrepancy profile on the Gaussian spectrum. Seeds are
    [seed, N, tag, batch index] and do not depend on the profile, so calls with the same `thetas` and `tag` are paired (common random
    numbers); profile None reproduces `simulate.prior_summaries` exactly."""
    thetas = np.asarray(thetas, dtype=float)
    spec = spec if spec is not None else simulate.make_spec(N, cfg)
    grid = fields.Grid(N, N * cfg["pixel"])
    kmag, w_full, _ = fields._rlayout(N, grid.L)
    lnk = np.log(np.where(kmag > 0, kmag, 1.0))
    prof = simulate._profile(profile, N, cfg["pixel"], cfg["kmax"], amp, cfg.get("analysis_kmin"))
    dprof = 0.0 if prof is None else np.asarray(prof(np.where(kmag > 0, kmag, 1.0)), dtype=float)
    out = []
    b = cfg["batch"]
    for index, i in enumerate(range(0, len(thetas), b)):
        th = thetas[i:i + b]
        rng = np.random.default_rng([cfg["seed"], N, tag, index])
        Zk = fields.white_noise_ft(rng, len(th), grid)
        P = np.exp(th[:, 0, None, None] - th[:, 1, None, None] * lnk[None] + dprof)
        P[:, kmag == 0] = 0.0
        xk = Zk * np.sqrt(P * N**2 / grid.L**2)
        if field == "lognormal":
            s2 = (w_full[None] * P).sum((1, 2)) / grid.L**2
            x = fields.lognormal_from_gaussian(sfft.irfft2(xk, s=(N, N)), s2[:, None, None], cfg.get("lognormal_normalize", True))
            xk = sfft.rfft2(x)
        out.append(summaries.summarize(xk, grid, spec)[summary])
    return np.log(np.concatenate(out))


def paired_template(field, N, cfg, theta_ref, tag, summary, profile, amp, K=5, base=None):
    """Delta_k for k = 1..K at each reference theta: mean over the first k paired runs of (alternative - base) log summary.
    Returns (n, K, d) cumulative means, and the base array (n, K, d) so that it can be reused for other profiles."""
    rep = np.repeat(np.asarray(theta_ref, float), K, axis=0)
    if base is None:
        base = summaries_at(field, N, cfg, rep, tag, summary).reshape(len(theta_ref), K, -1)
    alt = summaries_at(field, N, cfg, rep, tag, summary, profile, amp).reshape(len(theta_ref), K, -1)
    cum = np.cumsum(alt - base, axis=1) / np.arange(1, K + 1)[None, :, None]
    return cum, base


class BoxEnsemble:
    """An ensemble whose samples are the flow's raw samples (no rejection) projected onto the prior box (project=True), or left raw
    (project=False; used only for the scale sigma). Rejection sampling stalls (acceptance ~ 0) when a truth lies far outside the box,
    which is exactly the D2 case; the projection is the "edge-pinned" posterior of CLAUDE.md sec. 3k. Where the posterior mass is inside the
    box (every included A1/D1/O1 group is >= 3 sigma from the edge) the two conventions agree to the leaked mass (< 0.2%). Densities are
    the member flows' (DirectPosterior: -inf outside the box, so a truth outside the box has credibility 1)."""

    def __init__(self, ens, lo, hi, project=True):
        self.ens, self.lo, self.hi, self.project = ens, torch.as_tensor(lo, dtype=torch.float32), torch.as_tensor(hi, dtype=torch.float32), project

    def sample_batched(self, shape, x, **kw):
        with torch.no_grad():
            s = self.ens.sample_batched(shape, x=x, reject_outside_prior=False, **kw)
        return torch.maximum(torch.minimum(s, self.hi), self.lo) if self.project else s

    def log_prob_batched(self, th, x, **kw):
        with torch.no_grad():
            return self.ens.log_prob_batched(th, x, **kw)


def evaluate(ens, x, theta_true, sigma, S, seed, batch=200):
    """Posterior mean error in sigma units and HPD credibility of theta_true for each row of x (log summary).

    Returns (err (n, 2) signed = (mean - theta_true) / sigma, f_hpd (n,), mean (n, 2)). f_hpd = fraction of posterior samples with a
    higher density than theta_true (npe.calibration); a truth outside the prior box has density 0 and gets f = 1 (not covered)."""
    errs, fs, means = [], [], []
    for i in range(0, len(x), batch):
        xb = torch.as_tensor(np.asarray(x[i:i + batch]), dtype=torch.float32)
        tb = torch.as_tensor(np.asarray(theta_true[i:i + batch]), dtype=torch.float32)
        torch.manual_seed(seed + i)
        s = ens.sample_batched((S,), x=xb, show_progress_bars=False)
        lp_s = ens.log_prob_batched(s, xb, norm_posterior=False)
        lp_t = ens.log_prob_batched(tb[None], xb, norm_posterior=False)[0]
        m = s.mean(0)
        means.append(m.numpy())
        errs.append(((m - tb).numpy()) / np.asarray(sigma[i:i + batch]))
        fs.append((lp_s > lp_t[None]).float().mean(0).numpy())
    return np.concatenate(errs), np.concatenate(fs), np.concatenate(means)


def posterior_sd(ens, x, S, seed, batch=200):
    sds = []
    for i in range(0, len(x), batch):
        torch.manual_seed(seed + i)
        s = ens.sample_batched((S,), x=torch.as_tensor(np.asarray(x[i:i + batch]), dtype=torch.float32), show_progress_bars=False)
        sds.append(s.std(0).numpy())
    return np.concatenate(sds)


def included(theta_dag, sigma, lo, hi, sd_multiple):
    """theta_dag +- sd_multiple * sigma inside the box [lo, hi] (all components)."""
    td, sg = np.asarray(theta_dag), np.asarray(sigma)
    return bool(np.all(td - sd_multiple * sg >= np.asarray(lo)) and np.all(td + sd_multiple * sg <= np.asarray(hi)))


def pstar(harm, gain):
    """Break-even trust harm / (harm + gain): 0 if harm <= 0 (correcting never hurts), NaN if gain <= 0 (correcting never helps)."""
    harm, gain = np.asarray(harm, float), np.asarray(gain, float)
    out = np.where(gain <= 0, np.nan, np.where(harm <= 0, 0.0, harm / np.where(harm + gain == 0, 1.0, harm + gain)))
    return out if out.ndim else float(out)


def case_bootstrap(values, B=2000, seed=0, stat=np.mean):
    """Point estimate and 95% percentile interval of stat over resampled observations."""
    v = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), (B, len(v)))
    boot = stat(v[idx], axis=1)
    return float(stat(v)), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


# ---------------------------------------------------------------------------------------------------------
# Trust-weighted mixture remedy (CLAUDE.md sec. 3k addendum)
# ---------------------------------------------------------------------------------------------------------
def draw(ens, x, S, seed, batch=200):
    """Posterior samples (S, n, 2) with the seeding of `evaluate` (seed + start index of each batch), so that the same array and seed
    reproduce the samples that `evaluate` used."""
    out = []
    for i in range(0, len(x), batch):
        torch.manual_seed(seed + i)
        out.append(ens.sample_batched((S,), x=torch.as_tensor(np.asarray(x[i:i + batch]), dtype=torch.float32), show_progress_bars=False))
    return torch.cat(out, dim=1)


def logp(ens, theta, x, batch=200):
    """Unnormalised flow log-density (norm_posterior = False, as in `evaluate`). theta (S, n, 2) or (1, n, 2); x (n, d) -> (S, n)."""
    out = []
    for i in range(0, len(x), batch):
        out.append(ens.log_prob_batched(theta[:, i:i + batch], torch.as_tensor(np.asarray(x[i:i + batch]), dtype=torch.float32), norm_posterior=False))
    return torch.cat(out, dim=1)


def mixture_remedy(p, s_c, s_n, lp_cc, lp_nc, lp_cn, lp_nn, lp_c_t, lp_n_t):
    """Posterior p q_c + (1 - p) q_n from S samples of each. s_*: (S, n, 2); lp_ab = log q_a at samples from b (S, n); lp_*_t: log q at the truth (n,).
    The mixture takes the first round(pS) samples of q_c and the first S - round(pS) of q_n. Returns (mean (n, 2) = p mean_c + (1 - p) mean_n,
    HPD credibility f (n,) of the truth under the mixture density)."""
    S = s_c.shape[0]
    n_c = int(round(p * S))
    n_n = S - n_c
    lg = lambda q: float(np.log(q)) if q > 0 else -np.inf
    ld_c = torch.logaddexp(lp_cc + lg(p), lp_nc + lg(1 - p))             # mixture log-density at samples drawn from q_c
    ld_n = torch.logaddexp(lp_cn + lg(p), lp_nn + lg(1 - p))             # ... at samples drawn from q_n
    ld_t = torch.logaddexp(lp_c_t + lg(p), lp_n_t + lg(1 - p))
    ld = torch.cat([ld_c[:n_c], ld_n[:n_n]], dim=0)
    f = (ld > ld_t[None]).float().mean(0)
    return p * s_c.mean(0) + (1 - p) * s_n.mean(0), f


# ---------------------------------------------------------------------------------------------------------
# M7b (CLAUDE.md sec. 3l): template sensitivity and the iterated template
# ---------------------------------------------------------------------------------------------------------
def template_sensitivity(diff_pm, base_pm, s_fid, sigma, B=0, rng=None, level=0.90):
    """Sensitivity of the absorbed template shift to the reference theta, in posterior-sigma units.

    diff_pm (p, 2, K, d): paired (alternative - base) log summaries at theta0 - sigma_k e_k and theta0 + sigma_k e_k (index 0 = minus,
    1 = plus), the same K seeds at every point; base_pm (p, 2, K, d): the base summaries of those runs (tangent J by central differences
    with common random numbers); s_fid (n, d): base summaries at theta0 for the covariance (Hartlap-corrected); sigma (p,): the step and
    the unit. dDelta/dtheta_k = mean_i [diff(+) - diff(-)]_i / (2 sigma_k); A[j, k] = (Pi dDelta/dtheta_k)_j sigma_k / sigma_j with the
    Fisher projector Pi = (J^T C^-1 J)^-1 J^T C^-1 at theta0; D = spectral norm of A (the shift of the absorbed bias, in sigma_j, per
    sigma_k of error in theta_ref). With B > 0 the K runs are resampled jointly (pairing kept; C fixed) for a `level` percentile interval.
    Returns dict(D, A, D_lo, D_hi, n_boot_ok)."""
    from msbi import geometry
    diff_pm, base_pm, s_fid, sigma = (np.asarray(a, float) for a in (diff_pm, base_pm, s_fid, sigma))
    p = len(sigma)
    keep = s_fid.std(axis=0) > 1e-12 * np.maximum(1.0, np.abs(s_fid.mean(axis=0)))
    Cinv = geometry.hartlap_inverse(np.atleast_2d(np.cov(s_fid[:, keep], rowvar=False)), len(s_fid))

    def one(idx):
        J = np.stack([(base_pm[k, 1, idx].mean(0) - base_pm[k, 0, idx].mean(0)) / (2 * sigma[k]) for k in range(p)], axis=1)[keep]
        G = np.stack([(diff_pm[k, 1, idx].mean(0) - diff_pm[k, 0, idx].mean(0)) / (2 * sigma[k]) for k in range(p)], axis=1)[keep]
        Pi = np.linalg.solve(J.T @ Cinv @ J, J.T @ Cinv)
        A = (Pi @ G) * sigma[None, :] / sigma[:, None]
        return float(np.linalg.norm(A, 2)), A

    K = diff_pm.shape[2]
    D, A = one(np.arange(K))
    out = dict(D=D, A=A, D_lo=np.nan, D_hi=np.nan, n_boot_ok=0)
    if B:
        rng = rng if rng is not None else np.random.default_rng(0)
        bs = []
        for _ in range(B):
            try:
                bs.append(one(rng.integers(0, K, K))[0])
            except np.linalg.LinAlgError:
                continue
        a = (1 - level) / 2
        out.update(D_lo=float(np.quantile(bs, a)), D_hi=float(np.quantile(bs, 1 - a)), n_boot_ok=len(bs))
    return out


def iterate_template(x, theta_start, template_fn, mean_fn, sigma, tol=0.1, max_iter=5):
    """Iterated template correction. theta_ref(0) = theta_start (the uncorrected posterior mean); theta_ref(t+1) = mean_fn(x -
    template_fn(theta_ref(t))); an observation stops at the first t with max_j |theta_ref(t+1) - theta_ref(t)|_j / sigma_j < tol, or
    at t + 1 = max_iter (then it is flagged as not converged). template_fn and mean_fn take and return whole arrays (n rows, in the same
    order at every iteration, so that seeded functions use common random numbers); rows that have stopped keep their value.

    Returns dict(theta (n, p) final theta_ref, n_iter (n,) number of template corrections applied, converged (n,) bool,
    history (max_iter + 1, n, p) with theta_ref(0..max_iter) as computed (frozen rows repeat their final value))."""
    x, th = np.asarray(x, float), np.array(theta_start, float)
    sigma = np.broadcast_to(np.asarray(sigma, float), th.shape)
    n = len(th)
    active = np.ones(n, bool)
    n_iter, conv = np.zeros(n, int), np.zeros(n, bool)
    hist = [th.copy()]
    for t in range(max_iter):
        new = np.asarray(mean_fn(x - np.asarray(template_fn(th))), float)
        step = np.max(np.abs(new - th) / sigma, axis=1)
        upd = active.copy()
        th[upd] = new[upd]
        n_iter[upd] = t + 1
        done = upd & (step < tol)
        conv |= done
        active &= ~done
        hist.append(th.copy())
        if not active.any():
            break
    while len(hist) < max_iter + 1:
        hist.append(th.copy())
    return dict(theta=th, n_iter=n_iter, converged=conv, history=np.stack(hist))
