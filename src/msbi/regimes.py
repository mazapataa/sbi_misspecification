"""WP3 analytic grid (M6): the location model, the checks, the classifiers C1/C2/C3 and the routing remedies.

Model (CLAUDE.md sec. 2): x_i ~ N(mu, 1) and y_i ~ N(0, 1), i = 1..n, mu ~ N(0, tau^2). Regimes: A1 well specified; D1 contamination
(a fraction eps of the x_i shifted by +5); D2 prior misspecified (mu = +-offset tau); D3 the nuisance channel y shifted by
yshift / sqrt(n). Checks: prior check Q = xbar^2/(tau^2 + 1/n) + n ybar^2 ~ chi2_2; model checks (n-1) s_x^2 ~ chi2_{n-1} (two-sided) and the
y-mean z test, combined by Fisher's rule. Everything is analytic or simulated per dataset from sufficient statistics.
"""
import numpy as np
from scipy import stats, special

ALPHA, TAU, CONTAM_SHIFT, EPS0 = 0.05, 1.0, 5.0, 0.05
LABELS = ("A1", "D1", "D2", "D3")
REMEDIES = ("none", "widen", "robust")
ROUTE = {"A1": "none", "D1": "robust", "D2": "widen", "D3": "none"}   # the matching remedy per regime
FLAG_LABEL = {(0, 0): "A1", (0, 1): "D1", (1, 0): "D2", (1, 1): "D3"}  # pilot map (prior flag, model flag)


def simulate(rng, n, M, tau=TAU, eps=0.0, offset=None, yshift=0.0, full=False):
    """M datasets with contamination fraction eps (+5 shift), mu = +-offset*tau (None: mu ~ N(0, tau^2)) and ybar shifted by
    yshift/sqrt(n). Draw order as in the pilot (reference/toy_checks_rq1_rq2_rq3.py): mu, x, contamination, y. Returns the true mu and
    the sufficient statistics (plus x if full)."""
    mu = rng.normal(0, tau, M)
    if offset is not None:
        mu = rng.choice([-1, 1], M) * offset * tau
    x = rng.normal(mu[:, None], 1, (M, n))
    if eps > 0:
        x = x + CONTAM_SHIFT * (rng.random((M, n)) < eps)
    y = rng.normal(0, 1, (M, n)) + yshift / np.sqrt(n)
    out = dict(mu=mu, xbar=x.mean(1), s2=x.var(1, ddof=1), ybar=y.mean(1))
    if full:
        out["x"] = x
    return out


def p_values(st_, n, tau=TAU):
    """Prior-predictive p (chi2_2), x-variance model check p (two-sided), y-mean p, and Fisher's combination of the last two."""
    xb, yb, s2 = st_["xbar"], st_["ybar"], st_["s2"]
    p_prior = stats.chi2.sf(xb ** 2 / (tau ** 2 + 1 / n) + n * yb ** 2, 2)
    p_var = 2 * np.minimum(stats.chi2.cdf((n - 1) * s2, n - 1), stats.chi2.sf((n - 1) * s2, n - 1))
    p_y = 2 * stats.norm.sf(np.abs(yb) * np.sqrt(n))
    p_xy = stats.chi2.sf(-2 * (np.log(p_var) + np.log(p_y)), 4)
    return dict(p_prior=p_prior, p_var=p_var, p_y=p_y, p_model=p_xy)


def c1_labels(p, alpha=ALPHA, model="p_model"):
    """C1: two checks (prior-predictive, model check) -> pilot label map. model = 'p_model' (x variance + y) or 'p_var' (x only)."""
    P, M = (p["p_prior"] < alpha).astype(int), (p[model] < alpha).astype(int)
    return np.array([FLAG_LABEL[(a, b)] for a, b in zip(P, M)])


def influence_feature(st_, n, tau=TAU):
    """Influence-projected bias of the detected discrepancy direction, in posterior s.d. (INFERRED, our construction): the contamination
    template is the shift 5 eps of the x mean, eps is fitted from the excess variance 25 eps (1 - eps) = s2 - 1, and the influence map of the
    posterior mean E[mu | xbar] = n tau^2 xbar / (1 + n tau^2) is I = n tau^2 / (1 + n tau^2). Returns (b_hat / sigma_post, eps_hat)."""
    q = np.clip((st_["s2"] - 1) / CONTAM_SHIFT ** 2, 0, 0.25)
    eps_hat = (1 - np.sqrt(1 - 4 * q)) / 2
    infl = n * tau ** 2 / (1 + n * tau ** 2)
    return infl * CONTAM_SHIFT * eps_hat * np.sqrt(n + 1 / tau ** 2), eps_hat


def features(st_, n, tau=TAU):
    p = p_values(st_, n, tau)
    b, e = influence_feature(st_, n, tau)
    return dict(p, b_hat=b, eps_hat=e)


# ------------------------------------------------------------------ remedies
def _gauss_post(xbar, n, tau):
    prec = n + 1 / tau ** 2
    m, sd = n * xbar / prec, prec ** -0.5
    z = {0.68: stats.norm.ppf(0.84), 0.95: stats.norm.ppf(0.975)}
    return dict(mean=m, lo68=m - z[0.68] * sd, hi68=m + z[0.68] * sd, lo95=m - z[0.95] * sd, hi95=m + z[0.95] * sd)


def robust_posterior(x, tau=TAU, eps0=EPS0, shift=CONTAM_SHIFT, ngrid=161, chunk=200):
    """Contamination-model posterior of mu: x_i ~ (1 - eps0) N(mu, 1) + eps0 N(mu + shift, 1), mu ~ N(0, tau^2), on a grid
    xbar + [-1.5, 0.5] (wide enough for eps <= 0.2 and the prior pull). Mean and central 68%/95% intervals."""
    M, n = x.shape
    off = np.linspace(-1.5, 0.5, ngrid)
    out = {k: np.empty(M) for k in ("mean", "lo68", "hi68", "lo95", "hi95")}
    l0, l1 = np.log(1 - eps0), np.log(eps0)
    for a in range(0, M, chunk):
        xc = x[a:a + chunk]
        g = xc.mean(1)[:, None] + off[None]                                       # (m, G)
        d = xc[:, :, None] - g[:, None, :]                                        # (m, n, G)
        ll = np.logaddexp(l0 - 0.5 * d ** 2, l1 - 0.5 * (d - shift) ** 2).sum(1) - 0.5 * g ** 2 / tau ** 2
        w = np.exp(ll - ll.max(1, keepdims=True))
        w /= w.sum(1, keepdims=True)
        cdf = np.cumsum(w, 1)
        out["mean"][a:a + chunk] = (w * g).sum(1)
        for lab, q in (("lo68", 0.16), ("hi68", 0.84), ("lo95", 0.025), ("hi95", 0.975)):
            i = np.minimum((cdf < q).sum(1), ngrid - 1)
            out[lab][a:a + chunk] = g[np.arange(len(i)), i]
    return out


def remedy_outcomes(st_, x, n, tau=TAU):
    """Posterior summaries of mu under each remedy: none (prior tau), widen (prior 3 tau), robust (contamination model, prior tau)."""
    return {"none": _gauss_post(st_["xbar"], n, tau), "widen": _gauss_post(st_["xbar"], n, 3 * tau), "robust": robust_posterior(x, tau)}


def outcome_arrays(post, mu):
    """Per dataset: signed error in units of the unchanged posterior s.d. is applied by the caller; here error and coverage indicators."""
    return dict(err=post["mean"] - mu, cov68=((mu >= post["lo68"]) & (mu <= post["hi68"])).astype(float),
                cov95=((mu >= post["lo95"]) & (mu <= post["hi95"])).astype(float))


# ------------------------------------------------------------------ classifiers
def c2_cells(p, b_hat, alpha=ALPHA, b_tol=0.3):
    """The three H3 features as binary flags: prior check, model check (x variance + y), predicted bias >= b_tol sigma."""
    return ((p["p_prior"] < alpha).astype(int) * 4 + (p["p_model"] < alpha).astype(int) * 2 + (np.abs(b_hat) >= b_tol).astype(int))


class LookupClassifier:
    """C2: a lookup table on the 8 cells of (prior flag, model flag, influence flag), fitted on labelled training simulations with
    equal class weights (balanced prior); each cell predicts its most probable class."""

    def fit(self, cells, y):
        cnt = np.zeros((8, len(LABELS)))
        for k, lab in enumerate(LABELS):
            c = np.bincount(cells[y == lab], minlength=8)
            cnt[:, k] = c / max(c.sum(), 1)            # P(cell | class); equal class priors
        self.table = np.array(LABELS)[cnt.argmax(1)]
        self.cnt = cnt
        return self

    def predict(self, cells):
        return self.table[cells]


def c3_matrix(p, f):
    return np.column_stack([np.log10(np.maximum(p[k], 1e-300)) for k in ("p_prior", "p_var", "p_y", "p_model")] + [f["b_hat"], f["eps_hat"]])


def fit_c3(X, y, seed=0):
    """C3: gradient boosting on labelled simulations, the upper reference."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=seed).fit(X, y)


# ------------------------------------------------------------------ metrics
def confusion(truth, pred, labels=LABELS):
    cm = np.zeros((len(labels), len(labels)))
    for i, t in enumerate(labels):
        m = truth == t
        for j, l in enumerate(labels):
            cm[i, j] = np.mean(pred[m] == l) if m.any() else np.nan
    return cm


def balanced_accuracy(cm):
    return float(np.mean(np.diag(cm)))


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return c - h, c + h


def pilot_confusion(n=100, tau=1.0, M=4000, a=0.05, seed=7):
    """Reproduce the pilot (reference/toy_checks_rq1_rq2_rq3.py rq3): the confusion matrices of the two-check classifier with the model
    check on x only and on x + y, regimes D1 = 5% contamination at +5, D2 = mu +-4 tau, D3 = ybar shifted by 0.3 (= 3/sqrt(n) at n = 100)."""
    rng = np.random.default_rng(seed)
    spec = {"A1": {}, "D1": dict(eps=0.05), "D2": dict(offset=4.0), "D3": dict(yshift=3.0)}
    res = {}
    for reg in LABELS:
        if reg == "D3":
            st_ = simulate(rng, n, M, tau, yshift=0.3 * np.sqrt(n))
        else:
            st_ = simulate(rng, n, M, tau, **spec[reg])
        res[reg] = p_values(st_, n, tau)
    out = {}
    for name, key in (("x_only", "p_var"), ("x_and_y", "p_model")):
        cm = np.vstack([confusion(np.array([reg] * M), c1_labels(res[reg], a, key))[i] for i, reg in enumerate(LABELS)])
        out[name] = cm
    return out


# ------------------------------------------------------------------ assembling the severity grid from the per-regime batches
def scenario_tables(df, power_min=0.5):
    """Scenario-level tables from the batch table of scripts/run_wp3.py. A scenario is one severity per regime at one n.
    Returns (conf, pol): conf has one row per scenario and classifier with the four recalls, the balanced accuracy and `detectable`
    (each regime's own check has power >= power_min: D1 x-variance, D2 prior, D3 y-mean); pol has one row per scenario and policy
    with the equal-weight mean over the four regimes of mean |error| (units of the unchanged posterior s.d.) and coverage error."""
    import pandas as pd
    pw, pr, oc = (df[df.kind == k] for k in ("power", "pred", "outcome"))
    key = lambda d, reg, **kw: d[(d.regime == reg) & np.all([np.isclose(d[k], v) for k, v in kw.items()], axis=0)]
    conf, pol = [], []
    for n in sorted(df.n.unique()):
        for e in sorted(df[df.regime == "D1"].eps.unique()):
            for o in sorted(df[df.regime == "D2"].offset.unique()):
                for y in sorted(df[df.regime == "D3"].yshift.unique()):
                    sel = {"A1": dict(n=n), "D1": dict(n=n, eps=e), "D2": dict(n=n, offset=o), "D3": dict(n=n, yshift=y)}
                    power = dict(power_D1=key(pw, "D1", **sel["D1"]).power_p_var.iloc[0], power_D2=key(pw, "D2", **sel["D2"]).power_p_prior.iloc[0],
                                 power_D3=key(pw, "D3", **sel["D3"]).power_p_y.iloc[0])
                    det = all(v >= power_min for v in power.values())
                    for clf in pr.classifier.unique():
                        rec = {l: key(pr[pr.classifier == clf], l, **sel[l])[f"pred_{l}"].iloc[0] for l in LABELS}
                        conf.append(dict(n=n, eps=e, offset=o, yshift=y, classifier=clf, **{f"recall_{l}": v for l, v in rec.items()},
                                         bal_acc=float(np.mean(list(rec.values()))), detectable=det, **power))
                    for p in oc.policy.unique():
                        rows = [key(oc[oc.policy == p], l, **sel[l]) for l in LABELS]
                        if any(len(r) == 0 for r in rows):
                            continue
                        rows = pd.concat(rows)
                        pol.append(dict(n=n, eps=e, offset=o, yshift=y, policy=p, detectable=det,
                                        mean_abs_err=rows.mean_abs_err.mean(), cov_err=float((np.abs(rows.cov68 - 0.68) + np.abs(rows.cov95 - 0.95)).mean() / 2),
                                        bias_abs=rows.bias.abs().mean()))
    return pd.DataFrame(conf), pd.DataFrame(pol)


def bootstrap_mean(x, B=2000, seed=0):
    x = np.asarray(x, float)
    r = np.random.default_rng(seed).choice(x, (B, len(x))).mean(1)
    return float(x.mean()), float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))
