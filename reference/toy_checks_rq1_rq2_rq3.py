"""Toy checks behind the kill-experiment doc (21 Dec 2026).
Run: python -I toy_checks_rq1_rq2_rq3.py   (numpy, scipy, pandas)
RQ2: label-free scale-cut rule on a 2D Gaussian random field, P(k)=A k^-n, exact binned Whittle likelihood.
RQ1: residual-propagated vs template-propagated first-order bias.
RQ3: two-check regime classifier in a Gaussian location model with a nuisance channel.
"""
import numpy as np, scipy.stats as st, pandas as pd

KMAXALL, NB = 5.0, 20
th0 = np.array([0.0, 2.0])

def bins(L):
    kf = 2 * np.pi / L
    e = np.geomspace(2 * kf, KMAXALL, NB + 1)
    kc = np.sqrt(e[1:] * e[:-1])
    Nb = (e[1:] ** 2 - e[:-1] ** 2) * L ** 2 / (8 * np.pi)  # independent half-plane modes per bin
    return e, kc, Nb

def G(kc):
    return np.stack([np.ones_like(kc), -np.log(kc)], 1)  # d lnP / d(lnA, n)

def S2(k, kb, p=2):
    x = (k / kb) ** p
    return x / (1 + x)

sims = {
    "S1 f=.10 kb=1": lambda k: np.log(1 - 0.10 * S2(k, 1)),
    "S2 f=.15 kb=.5": lambda k: np.log(1 - 0.15 * S2(k, 0.5)),
    "S3 f=.05 kb=2": lambda k: np.log(1 - 0.05 * S2(k, 2)),
    "S4 f=.20 kb=3 sharp": lambda k: np.log(1 - 0.20 * S2(k, 3, 4)),
    "S5 bump 5% at k=1": lambda k: np.log(1 + 0.05 * np.exp(-0.5 * (np.log(k) / 0.3) ** 2)),
    "D1 pure tilt eps=.02": lambda k: -0.02 * np.log(k),
    "A1 none": lambda k: 0 * k,
}

def fit(Phat, Nb, g, iters=30):
    """Whittle fit on binned spectra, Newton, vectorised over rows."""
    P = np.atleast_2d(Phat)
    th = np.linalg.lstsq(g, np.log(P).T, rcond=None)[0].T
    for _ in range(iters):
        r = P * np.exp(-(th @ g.T))
        grad = ((1 - r) * Nb) @ g
        H = np.einsum("nb,bi,bj->nij", r * Nb, g, g)
        th = th - np.linalg.solve(H, grad[..., None])[..., 0]
    return th

def rq2(R=400, seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    for L in [250, 500, 1000, 2000]:
        e, kc, Nb = bins(L); g = G(kc)
        for name, d in sims.items():
            Pstar = np.exp(g @ th0 + d(kc))
            draws = Pstar * rng.gamma(Nb, 1 / Nb, size=(R, NB))
            for j in range(3, NB + 1):
                gj, Nj = g[:j], Nb[:j]
                tdag = fit(Pstar[:j], Nj, gj)[0]
                C = np.linalg.inv((gj * Nj[:, None]).T @ gj); sig = np.sqrt(np.diag(C))
                bias = (tdag - th0) / sig
                lam = np.sum(Nj * (Pstar[:j] / np.exp(gj @ tdag) - 1) ** 2)
                crit = st.chi2.ppf(0.95, j - 2)
                th = fit(draws[:, :j], Nj, gj)
                stat = np.sum(Nj * (draws[:, :j] / np.exp(th @ gj.T) - 1) ** 2, 1)
                rows.append(dict(L=L, sim=name, j=j, kmax=e[j], maxb=np.abs(bias).max(), lam=lam,
                                 rej=stat > crit, FoM=1 / np.sqrt(np.linalg.det(C))))
    df = pd.DataFrame(rows); out = []
    for (L, s), g_ in df.groupby(["L", "sim"], sort=False):
        g_ = g_.sort_values("j").reset_index(drop=True)
        allok = (g_.maxb.values <= 0.3).cumprod().astype(bool)
        io = np.where(allok)[0].max() if allok.any() else None
        rej = np.stack(g_.rej.values, 1)
        first = np.where(rej.any(1), rej.argmax(1), rej.shape[1])
        si = np.clip(first - 1, 0, None); selb = g_.maxb.values[si]
        out.append(dict(L=L, sim=s, kmax_oracle=g_.kmax[io] if io is not None else np.nan,
                        kmax_rule_med=np.median(g_.kmax.values[si]), P_bias_gt_0p3=np.mean(selb > 0.3),
                        gamma2=g_.lam.iloc[-1] / g_.maxb.iloc[-1] ** 2 if g_.maxb.iloc[-1] > 0 else np.nan))
    return pd.DataFrame(out)

def rq1_residual_vs_template(L=1000):
    e, kc, Nb = bins(L); g = G(kc)
    C = np.linalg.inv((g * Nb[:, None]).T @ g); sig = np.sqrt(np.diag(C))
    for name, d in sims.items():
        dk = d(kc); Pstar = np.exp(g @ th0 + dk); tdag = fit(Pstar, Nb, g)[0]
        blin = C @ (g.T @ (Nb * dk))
        bres = C @ (g.T @ (Nb * (np.log(Pstar) - g @ tdag)))
        print(f"{name:22s} exact {np.round((tdag-th0)/sig,2)} template {np.round(blin/sig,2)} residual {np.round(bres/sig,3)}")

def rq3(n=100, tau=1.0, M=4000, a=0.05, seed=7):
    rng = np.random.default_rng(seed)
    labels = ["A1", "D1", "D2", "D3"]; mp = {(0, 0): "A1", (0, 1): "D1", (1, 0): "D2", (1, 1): "D3"}
    res = {}
    for reg in labels:
        mu = rng.normal(0, tau, M)
        if reg == "D2": mu = rng.choice([-1, 1], M) * 4 * tau
        x = rng.normal(mu[:, None], 1, (M, n))
        if reg == "D1": x = x + 5 * (rng.random((M, n)) < 0.05)
        y = rng.normal(0, 1, (M, n)) + (0.3 if reg == "D3" else 0)
        xb, yb, s2 = x.mean(1), y.mean(1), x.var(1, ddof=1)
        p_prior = st.chi2.sf(xb ** 2 / (tau ** 2 + 1 / n) + n * yb ** 2, 2)
        p_var = 2 * np.minimum(st.chi2.cdf((n - 1) * s2, n - 1), st.chi2.sf((n - 1) * s2, n - 1))
        p_y = 2 * st.norm.sf(np.abs(yb) * np.sqrt(n))
        res[reg] = (p_prior, p_var, st.chi2.sf(-2 * (np.log(p_var) + np.log(p_y)), 4))
    for name, idx in [("model check: x variance only", 1), ("model check: x variance + y", 2)]:
        cm = pd.DataFrame(0.0, index=labels, columns=labels)
        for reg in labels:
            pred = np.array([mp[(int(u < a), int(v < a))] for u, v in zip(res[reg][0], res[reg][idx])])
            for l in labels: cm.loc[reg, l] = np.mean(pred == l)
        print(name); print(cm.round(3)); print("balanced accuracy", round(float(np.mean(np.diag(cm.values))), 3))

if __name__ == "__main__":
    print(rq2().round(3).to_string()); rq1_residual_vs_template(); rq3()
