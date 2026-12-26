"""WP2 (M4) procedures that need simulations and a posterior: the exact-likelihood control and the per-cell case study."""
import numpy as np

from msbi import discrepancy, geometry, influence, spectra


def exact_control(N, profile="S1", amp=0.25, n_forward=20000, seed=0):
    """Positive control: estimator (a) with the *exact* likelihood of the binned Gaussian-field power spectrum.

    Posterior samples are drawn from the exact Whittle posterior of the lattice-binned spectrum (flat prior, N(theta0, F^-1) to the
    order the control needs), forward simulations from the exact Gamma likelihood at those samples, and the map is
    I = Cov(theta, ln Phat) C^-1. The template is the noise-free log-shift of the expected binned spectrum. Compared with the
    first-order absorbed shift Pi Delta (b_lin, theta units) of the per-mode lattice analysis (geometry.analyze), which is what the
    map must reproduce. A small amplitude keeps the template in the first-order regime."""
    L = N * spectra.PIXEL
    lat = spectra.lattice(N, L)
    gb, modes = lat.bins(), lat.modes()
    prof = discrepancy.get(profile, amp)
    g = spectra.design(gb.ku)
    P0 = np.exp(g @ spectra.TH0)
    mu0, dmu = gb.mean_and_grad(spectra.TH0)
    Jx = dmu / mu0[:, None]
    Delta = np.log(gb.mean(P0 * np.exp(prof(gb.ku)))) - np.log(mu0)
    Fb = Jx.T @ (gb.n[:, None] * Jx)
    rng = np.random.default_rng(seed)
    theta = rng.multivariate_normal(spectra.TH0, np.linalg.inv(Fb), n_forward)
    x = np.log(gb.sample(np.exp(theta @ g.T), rng, n_forward))
    x0 = np.log(gb.sample(P0, rng, n_forward))
    C = np.cov(x0, rowvar=False)
    Cinv = geometry.hartlap_inverse(C, n_forward)
    I = influence.influence_covariance(theta, x, Cinv)
    ref = geometry.analyze(prof, modes).absorbed                       # Pi Delta, per-mode lattice, theta units
    binned_lin = influence.fisher_prediction(Jx, Cinv, Delta)          # the same projection with the binned summary
    pred = I @ Delta
    rel = lambda a, b: float(np.linalg.norm(a - b) / np.linalg.norm(b))
    return dict(N=N, profile=profile, amp=amp, n_forward=n_forward, rel_err_vs_per_mode=rel(pred, ref),
                rel_err_vs_binned_linear=rel(pred, binned_lin), binned_vs_per_mode=rel(binned_lin, ref), pred=pred, ref=ref)


# ---------------------------------------------------------------------------------------------------------
# Case study per (field, N, summary) on the ensemble posterior
# ---------------------------------------------------------------------------------------------------------
import pandas as pd
import torch

from msbi import simulate

METHODS = ("direct", "fisher", "infl_a", "infl_b")


def posterior_mean_fn(ens, S, seed, batch=1000):
    """x (n, d) -> posterior means (n, 2) from S samples per row (the ensemble splits S between its members)."""
    def f(x):
        x = torch.as_tensor(np.asarray(x, dtype=np.float32))
        torch.manual_seed(seed)
        return np.concatenate([ens.sample_batched((S,), x=x[i:i + batch], show_progress_bars=False).mean(0).numpy()
                               for i in range(0, len(x), batch)])
    return f


def scale_bands(summary, d):
    """PS: three contiguous thirds of the k bins (low, mid, high k); l1: one band per wavelet scale."""
    return [np.array(b) for b in np.array_split(np.arange(d), 3)] if summary == "ps" else [np.array([i]) for i in range(d)]


class SummaryProvider:
    """Where run_cell_m4 gets its summaries: x-space features of settings (common seeds) and at prior draws. Default: the PS or l1 summary,
    in logs (what the NPEs take). `CnnProvider` returns the CNN's 16-dim output (identity transform)."""
    transform = staticmethod(np.log)

    def __init__(self, field, N, cfg, summary, workers=1):
        self.field, self.N, self.cfg, self.summary, self.workers = field, N, cfg, summary, workers

    def cell(self, settings, n, tag):
        return simulate.run_cell(self.field, self.N, self.cfg, self.workers, settings, n_sims=n, seed_tag=tag)["arrays"][self.summary]

    def prior(self, thetas, tag):
        return simulate.prior_summaries(self.field, self.N, self.cfg, thetas, tag=tag)[self.summary]


class CnnProvider(SummaryProvider):
    transform = staticmethod(lambda x: np.asarray(x))

    def __init__(self, field, N, cfg, model_path, workers=1):
        super().__init__(field, N, cfg, "cnn", workers)
        self.spec = simulate.CnnSpec(model_path)

    def cell(self, settings, n, tag):
        return simulate.run_cell(self.field, self.N, self.cfg, self.workers, settings, n_sims=n, seed_tag=tag, spec=self.spec)["arrays"]["cnn"]

    def prior(self, thetas, tag):
        return simulate.prior_summaries(self.field, self.N, self.cfg, thetas, tag=tag, spec=self.spec)["cnn"]


def _sample(ens, n, x, seed):
    torch.manual_seed(seed)
    return ens.sample_batched((n,), x=torch.as_tensor(np.asarray(x, dtype=np.float32)), show_progress_bars=False)


def run_cell_m4(field, N, summary, theta0s, ens, cfg, profiles, amps, ks=(1, 5, 25), S_truth=400, S_direct=1000, n_fwd=512,
                n_fid=1000, n_alt=225, n_sets=10, set_size=200, n_truth=200, workers=1, log=print, n_a1=250, provider=None):
    """All M4 / M4b cases of one (field, N, summary): returns (predictions, band contributions, maps, A1 noise-floor draws).

    Two template designs per case (column `design`): 'paired' (K alternative runs with the base simulator's seeds, nearly
    noise-free) and 'unpaired' (K alternative runs with independent seeds against M_base = n_fid base runs: the template carries
    noise ~ C^1/2/sqrt(K)). Posterior sampling is seeded, so reruns reproduce to all decimals."""
    lo, hi = np.array(cfg["prior"]["lo"]), np.array(cfg["prior"]["hi"])
    c = dict(cfg, batch=25)
    h = np.asarray(cfg["h"], float)
    provider = provider or SummaryProvider(field, N, c, summary, workers)
    tf = provider.transform
    rows, band_rows, a1_rows, maps = [], [], [], {}
    for t, th0 in enumerate(theta0s):
        sd0 = 1000 * (t + 1)
        f_truth, f_dir = posterior_mean_fn(ens, S_truth, sd0 + 1), posterior_mean_fn(ens, S_direct, sd0 + 2)
        tag = 200 + 10 * t
        S1 = [("fid", tuple(th0), None)]
        for i in range(2):
            for sg, nm in ((-1, "-"), (1, "+")):
                th = th0.copy()
                th[i] += sg * h[i]
                S1.append((f"p{i}{nm}", tuple(th), None))
        r1 = provider.cell(S1, n_fid, tag)
        S2 = [(f"{p}|{m}", tuple(th0), p, m) for p in profiles for m in amps]
        r2 = provider.cell(S2, n_alt, tag)                                  # paired seeds
        r2u = provider.cell(S2, max(ks), tag + 3)                           # independent seeds
        r3 = provider.cell(S1[:1], n_sets * set_size, tag + 1)[0]
        x_a1 = tf(provider.cell(S1[:1], n_a1, tag + 4)[0])
        fid, x1 = tf(r1[0]), tf(r1)
        J = np.stack([(x1[2 + 2 * i].mean(0) - x1[1 + 2 * i].mean(0)) / (2 * h[i]) for i in range(2)], axis=1)
        Cinv = geometry.hartlap_inverse(np.cov(fid, rowvar=False), len(fid))
        mu_ref = fid.mean(0)
        xr = torch.as_tensor(mu_ref[None], dtype=torch.float32)
        sigma = _sample(ens, 2000, xr, sd0 + 3)[:, 0].numpy().std(0)
        th_s = _sample(ens, n_fwd, xr, sd0 + 4)[:, 0].numpy()
        x_f = tf(provider.prior(th_s, tag + 2))
        Ia = influence.influence_covariance(th_s, x_f, Cinv)
        f_b = posterior_mean_fn(ens, 2000, 77)
        Ib = influence.influence_jacobian(lambda x: f_b(x[None])[0], mu_ref, 0.5 * fid.std(0))
        res_A1 = [influence.fit_residual(tf(r3[k * set_size:(k + 1) * set_size]).mean(0) - mu_ref, J, Cinv) for k in range(n_sets)]
        floors = {w: np.max([np.abs(I @ r) / sigma for r in res_A1], axis=0) for w, I in (("a", Ia), ("b", Ib))}
        maps[t] = dict(theta0=th0, J=J, Cinv=Cinv, Ia=Ia, Ib=Ib, sigma=sigma, floors_a=floors["a"], floors_b=floors["b"], mu_ref=mu_ref)
        m_fid_t, m_fid_d = f_truth(fid[:n_truth]), f_dir(fid[n_truth:n_alt])
        m_base = f_dir(fid).mean(0)                                   # M_base base runs through the NPE (unpaired direct baseline)
        bands = scale_bands(summary, fid.shape[1])

        def predict(dK, direct):
            return {"direct": direct, "fisher": influence.fisher_prediction(J, Cinv, dK) / sigma, "infl_a": Ia @ dK / sigma, "infl_b": Ib @ dK / sigma}

        # A1 noise floor of the unpaired templates: alternative = base simulator with independent seeds
        m_a1 = f_dir(x_a1)
        for K in ks:
            for g in range(len(x_a1) // K):
                sl = slice(g * K, (g + 1) * K)
                bh = predict(x_a1[sl].mean(0) - mu_ref, (m_a1[sl].mean(0) - m_base) / sigma)
                for meth in METHODS:
                    a1_rows.append(dict(field=field, N=N, summary=summary, theta0_idx=t, K=K, draw=g, method=meth, bhat_lnA=bh[meth][0], bhat_n=bh[meth][1]))
        for j, (p, m) in enumerate((p, m) for p in profiles for m in amps):
            xa, xu = tf(r2[j]), tf(r2u[j])
            m_alt = f_truth(xa[:n_truth])
            btrue = (m_alt - m_fid_t).mean(0) / sigma
            bse = (m_alt - m_fid_t).std(0, ddof=1) / np.sqrt(n_truth) / sigma
            tdag = m_alt.mean(0)
            included = bool(np.all(tdag - 4 * sigma >= lo) and np.all(tdag + 4 * sigma <= hi))
            included3 = bool(np.all(tdag - 3 * sigma >= lo) and np.all(tdag + 3 * sigma <= hi))
            dtrue = (xa[:n_truth] - fid[:n_truth]).mean(0)
            b_or = {w: I @ dtrue / sigma for w, I in (("a", Ia), ("b", Ib))}
            nb = np.linalg.norm(btrue)
            fails = bool(np.linalg.norm(b_or["b"] - btrue) > 0.25 * nb)      # first order fails (map b, the NPE's own local linearisation)
            fails_a = bool(np.linalg.norm(b_or["a"] - btrue) > 0.25 * nb)
            r_obs = influence.fit_residual(xa[:n_truth].mean(0) - mu_ref, J, Cinv)
            I_r = {w: I @ r_obs / sigma for w, I in (("a", Ia), ("b", Ib))}
            m_alt_d, m_alt_u = f_dir(xa[n_truth:n_alt]), f_dir(xu)
            common = dict(field=field, N=N, summary=summary, theta0_idx=t, theta0_lnA=th0[0], theta0_n=th0[1], profile=p, amp=m,
                          btrue_lnA=btrue[0], btrue_n=btrue[1], btrue_se_lnA=bse[0], btrue_se_n=bse[1], sigma_lnA=sigma[0], sigma_n=sigma[1],
                          theta_dag_lnA=tdag[0], theta_dag_n=tdag[1], included=included, included_3sigma=included3, first_order_fails=fails, first_order_fails_a=fails_a)
            for K in ks:
                bh = predict(influence.template(xa[n_truth:n_alt], fid[n_truth:n_alt], K), (m_alt_d[:K] - m_fid_d[:K]).mean(0) / sigma)
                fl = {w: influence.validity_flag(I_r[w], bh["infl_" + w], floors[w]) for w in ("a", "b")}
                bu = predict(xu[:K].mean(0) - mu_ref, (m_alt_u[:K].mean(0) - m_base) / sigma)
                for design, b_, f_ in (("paired", bh, fl), ("unpaired", bu, {"a": np.nan, "b": np.nan})):
                    for meth in METHODS:
                        rows.append(dict(common, design=design, K=K, method=meth, bhat_lnA=b_[meth][0], bhat_n=b_[meth][1], flag_a=f_["a"], flag_b=f_["b"],
                                         Ir_a_lnA=I_r["a"][0], Ir_a_n=I_r["a"][1], Ir_b_lnA=I_r["b"][0], Ir_b_n=I_r["b"][1]))
            dK = influence.template(xa[n_truth:n_alt], fid[n_truth:n_alt], max(ks))
            for bi, part in enumerate(influence.band_contributions(Ia, dK, bands) / sigma):
                band_rows.append(dict(field=field, N=N, summary=summary, theta0_idx=t, profile=p, amp=m, band=bi, n_bands=len(bands), part_lnA=part[0], part_n=part[1]))
        log(f"  {field} N={N} {summary} theta0 #{t}: sigma {sigma.round(3)}, flag floors a {floors['a'].round(3)} b {floors['b'].round(3)}")
    return pd.DataFrame(rows), pd.DataFrame(band_rows), maps, pd.DataFrame(a1_rows)


# ---------------------------------------------------------------------------------------------------------
# Analysis of the M4 table (one row per case x K x method)
# ---------------------------------------------------------------------------------------------------------
from msbi import io as _io

CASE = ["field", "N", "summary", "theta0_idx", "profile", "amp"]


def load_m4(root, experiment="wp2inf", design="paired", where=None):
    """Concatenated prediction table of one template design ('paired' or 'unpaired'; with the true |b|, relative error and component
    sign agreement) and the band table."""
    tabs, bands = [], []
    for d in _io.list_runs(root, experiment):
        r = _io.load_run(d)
        if where is not None and not where(r.config):
            continue
        tabs.append(r.table)
        bands.append(pd.read_parquet(d / "bands.parquet"))
    t = pd.concat(tabs, ignore_index=True)
    t = t[t.design == design].reset_index(drop=True)
    bt = t[["btrue_lnA", "btrue_n"]].to_numpy()
    t["btrue_norm"] = np.linalg.norm(bt, axis=1)
    t["rel_err"] = influence.relative_error(t[["bhat_lnA", "bhat_n"]].to_numpy(), bt)
    big = np.abs(bt) >= 0.1
    agree = np.sign(t[["bhat_lnA", "bhat_n"]].to_numpy()) == np.sign(bt)
    t["sign_n"], t["sign_ok"] = big.sum(1), (agree & big).sum(1)
    return t, pd.concat(bands, ignore_index=True)


def _case_wide(t, col, band=None):
    w = t.pivot_table(index=CASE, columns=["method", "K"], values=col)
    if band is not None:
        bn = t.drop_duplicates(CASE).set_index(CASE).btrue_norm.reindex(w.index)
        w = w[(bn >= band[0]) & (bn <= band[1])]
    return w


def median_error_table(t, band=(0.1, 1.0), B=1000, seed=0):
    """Median relative error per method and K with 95% bootstrap intervals over cases, for included cases: on the band
    band[0] <= ||b_true|| <= band[1] and overall."""
    rng = np.random.default_rng(seed)
    rows = []
    inc = t[t.included]
    for label, bnd in (("band", band), ("overall", None)):
        w = _case_wide(inc, "rel_err", bnd)
        idx = rng.integers(0, len(w), (B, len(w)))
        v = w.to_numpy()
        boot = np.stack([np.nanmedian(v[i], axis=0) for i in idx])
        for j, (meth, K) in enumerate(w.columns):
            rows.append(dict(subset=label, method=meth, K=K, median=float(np.nanmedian(v[:, j])), lo=np.percentile(boot[:, j], 2.5),
                             hi=np.percentile(boot[:, j], 97.5), n_cases=len(w)))
    return pd.DataFrame(rows)


def sign_table(t, band=None, B=1000, seed=0):
    """Fraction of components with |b_true| >= 0.1 whose sign is predicted correctly, per method and K, bootstrap over cases."""
    rng = np.random.default_rng(seed)
    inc = t[t.included]
    ok, n = _case_wide(inc, "sign_ok", band), _case_wide(inc, "sign_n", band)
    idx = rng.integers(0, len(ok), (B, len(ok)))
    rows = []
    for j, (meth, K) in enumerate(ok.columns):
        a, b = ok.to_numpy()[:, j], n.to_numpy()[:, j]
        boot = np.array([a[i].sum() / b[i].sum() for i in idx])
        rows.append(dict(method=meth, K=K, sign_agreement=a.sum() / b.sum(), lo=np.percentile(boot, 2.5), hi=np.percentile(boot, 97.5), n_components=int(b.sum())))
    return pd.DataFrame(rows)


def flag_table(t, K=25, which="b", B=1000, seed=0):
    """Hit rate of the first-order-validity flag on cases where first order fails (the noise-free template prediction misses the
    realized bias by > 25%), and its false-alarm rate on the others; bootstrap intervals over cases."""
    rng = np.random.default_rng(seed)
    c = t[(t.K == K) & (t.method == f"infl_{which}") & t.included].drop_duplicates(CASE).assign(flag=lambda d: d[f"flag_{which}"])
    rows = []
    for label, g in (("all", c), *[(f"{k}", g) for k, g in c.groupby("summary")], *[(f"{k}", g) for k, g in c.groupby("field")]):
        fail, flag = g.first_order_fails.to_numpy(), g.flag.to_numpy()
        def rates(i):
            f, fl = fail[i], flag[i]
            return (fl[f].mean() if f.any() else np.nan), (fl[~f].mean() if (~f).any() else np.nan)
        pt = rates(np.arange(len(g)))
        boot = np.array([rates(rng.integers(0, len(g), len(g))) for _ in range(B)])
        rows.append(dict(subset=label, n_cases=len(g), n_fail=int(fail.sum()), hit_rate=pt[0], hit_lo=np.nanpercentile(boot[:, 0], 2.5), hit_hi=np.nanpercentile(boot[:, 0], 97.5),
                         false_alarm=pt[1], fa_lo=np.nanpercentile(boot[:, 1], 2.5), fa_hi=np.nanpercentile(boot[:, 1], 97.5)))
    return pd.DataFrame(rows)


def paired_difference(t, a, b, K, band=(0.1, 1.0), B=1000, seed=0):
    """Median over cases of err(a) - err(b) at fixed K (negative: a is better), with a paired bootstrap interval."""
    w = _case_wide(t[t.included], "rel_err", band)
    d = (w[(a, K)] - w[(b, K)]).dropna().to_numpy()
    rng = np.random.default_rng(seed)
    boot = np.array([np.median(d[rng.integers(0, len(d), len(d))]) for _ in range(B)])
    return dict(a=a, b=b, K=K, median_diff=float(np.median(d)), lo=float(np.percentile(boot, 2.5)), hi=float(np.percentile(boot, 97.5)), n=len(d))


def load_a1(root, experiment="wp2inf"):
    """A1 noise-floor draws of the unpaired templates (alternative = base simulator, independent seeds)."""
    return pd.concat([pd.read_parquet(d / "a1.parquet") for d in _io.list_runs(root, experiment)], ignore_index=True)


def flag_v2_table(t, K=25, design="paired", B=1000, seed=0):
    """Flag v2: first-order failure flagged when ||bhat_direct - bhat_(b)|| > 0.25 ||bhat_(b)||. The gap between the full NPE response
    and its linearisation is the second-order term. Hit rate on the genuine failures (defined on the realized bias, map b) and false-alarm
    rate on the rest, with bootstrap intervals over cases, from the same K runs of the given design."""
    rng = np.random.default_rng(seed)
    d = t[(t.K == K) & (t.design == design) & t.included]
    w = d.pivot_table(index=CASE, columns="method", values=["bhat_lnA", "bhat_n"])
    gap = np.hypot(w[("bhat_lnA", "direct")] - w[("bhat_lnA", "infl_b")], w[("bhat_n", "direct")] - w[("bhat_n", "infl_b")])
    nb = np.hypot(w[("bhat_lnA", "infl_b")], w[("bhat_n", "infl_b")])
    flag = (gap > 0.25 * nb).to_numpy()
    fail = d[d.method == "infl_b"].drop_duplicates(CASE).set_index(CASE).first_order_fails.reindex(w.index).to_numpy()
    summ = w.index.get_level_values("summary").to_numpy()
    out = []
    for label, m in (("all", np.ones(len(w), bool)), ("ps", summ == "ps"), ("l1", summ == "l1")):
        f, fl = fail[m], flag[m]
        def rates(i):
            return (fl[i][f[i]].mean() if f[i].any() else np.nan), (fl[i][~f[i]].mean() if (~f[i]).any() else np.nan)
        pt = rates(np.arange(len(f)))
        boot = np.array([rates(rng.integers(0, len(f), len(f))) for _ in range(B)])
        out.append(dict(design=design, K=K, subset=label, n_cases=int(m.sum()), n_fail=int(f.sum()), hit_rate=pt[0], hit_lo=np.nanpercentile(boot[:, 0], 2.5),
                        hit_hi=np.nanpercentile(boot[:, 0], 97.5), false_alarm=pt[1], fa_lo=np.nanpercentile(boot[:, 1], 2.5), fa_hi=np.nanpercentile(boot[:, 1], 97.5)))
    return pd.DataFrame(out)


def included_at(t, sd_multiple, lo, hi):
    """Inclusion rule at theta_dagger +- sd_multiple posterior s.d. (4 is the pre-registered primary rule; 3 is a secondary sensitivity check)."""
    td = t[["theta_dag_lnA", "theta_dag_n"]].to_numpy()
    sg = t[["sigma_lnA", "sigma_n"]].to_numpy()
    return ((td - sd_multiple * sg >= np.asarray(lo)) & (td + sd_multiple * sg <= np.asarray(hi))).all(axis=1)


def error_by_bin(t, bins=(0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 100.0)):
    """Median relative error by |b| bin and K for each method, next to the pre-registered curve 1 / (|b| sqrt(K)) at the bin's median |b|."""
    d = t[t.included & (t.btrue_norm >= bins[0])].copy()
    d["bin"] = pd.cut(d.btrue_norm, list(bins))
    g = d.groupby(["K", "bin", "method"], observed=True).agg(err=("rel_err", "median"), b_median=("btrue_norm", "median"), n=("rel_err", "size")).reset_index()
    w = g.pivot_table(index=["K", "bin"], columns="method", values="err", observed=True)
    ref = g[g.method == "direct"].set_index(["K", "bin"])
    w["curve"] = 1.0 / (ref.b_median * np.sqrt(ref.index.get_level_values("K")))
    w["n"] = ref.n
    return w.reset_index()


def a1_floor_table(a1):
    """Distribution of b-hat for the A1 template (alternative = base simulator, independent seeds) per method and K, in sigma units:
    per-component s.d., median and 95th percentile of ||b-hat||, and the analytic s.d. 1/sqrt(K)."""
    a = a1.assign(nrm=np.hypot(a1.bhat_lnA, a1.bhat_n))
    f = a.groupby(["K", "method"]).agg(sd_lnA=("bhat_lnA", "std"), sd_n=("bhat_n", "std"), median_norm=("nrm", "median"),
                                       p95_norm=("nrm", lambda x: np.percentile(x, 95)), n=("nrm", "size")).reset_index()
    f["analytic_sd"] = 1 / np.sqrt(f.K)
    return f
