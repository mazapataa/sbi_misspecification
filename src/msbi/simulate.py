"""Common-random-number simulation of field summaries at many settings (WP1, M2).

One white-noise realization per seed is shared by every setting (fiducial, +-h parameter steps, alternative profiles),
so paired differences isolate the effect of the setting. The discrepancy profiles act on the *Gaussian* spectrum; for
lognormal fields the Gaussian field is then exponentiated with the unit-mean shift for that setting.
"""
import os
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import scipy.fft as sfft

from msbi import discrepancy, fields, geometry, spectra, summaries

SUMMARY_NAMES = ("ps", "peaks", "l1")


def build_settings(cfg, N):
    """[(name, theta, profile)]: fiducial, central-difference steps, optional half steps (small N), alternatives."""
    h = np.asarray(cfg["h"], float)
    th0 = spectra.TH0
    out = [("fid", tuple(th0), None)]
    scales = [("", 1.0)] + ([("h2", 0.5)] if N <= cfg["half_step_check_max_N"] else [])
    for tag, f in scales:
        for i in range(2):
            for sign, sg in (("+", 1), ("-", -1)):
                th = th0.copy()
                th[i] += sg * f * h[i]
                out.append((f"p{i}{sign}{tag}", tuple(th), None))
    out += [(p, tuple(th0), p) for p in cfg["profiles"]]
    return out


@lru_cache(maxsize=None)
def _profile(name, N, pixel, kmax, m):
    if name is None:
        return None
    if name == "O1":
        L = N * pixel
        return discrepancy.make_o1(L, kmax, "S5", m, bins=spectra.lattice(N, L, kmax).modes())
    return discrepancy.get(name, m)


def make_spec(N, cfg):
    lat = spectra.lattice(N, N * cfg["pixel"], cfg["kmax"])
    s = cfg["summaries"]
    return summaries.SummarySpec(edges=lat.bins(s["ps"]["n_bins"], s["ps"]["min_modes"]).edges,
                                 sigmas_pix=tuple(s["sigmas_pix"]), nu_edges=tuple(s["nu_edges"]))


def _spectrum(theta, prof):
    th = np.asarray(theta)

    def P(k):
        lnP = th[0] - th[1] * np.log(k)
        return np.exp(lnP if prof is None else lnP + prof(k))
    return P


def _batch(args):
    field, N, cfg, settings, spec, index, n, seed_tag = args
    grid = fields.Grid(N, N * cfg["pixel"])
    rng = np.random.default_rng([cfg["seed"], N, seed_tag, index])
    Zk = fields.white_noise_ft(rng, n, grid)
    out = {}
    for name, theta, prof in settings:
        P = _spectrum(theta, _profile(prof, N, cfg["pixel"], cfg["kmax"], cfg["amplitude"]))
        xk = Zk * fields._amp(P, grid)
        if field == "lognormal":
            x = fields.lognormal_from_gaussian(sfft.irfft2(xk, s=(N, N)), fields.gaussian_variance(P, grid))
            xk = sfft.rfft2(x)
        out[name] = summaries.summarize(xk, grid, spec)
    return index, out


def calibrate(field, N, cfg, spec):
    """Fixed unit for the peak heights: mean and std of the sigma = 1 pixel field at the fiducial, from independent maps."""
    grid = fields.Grid(N, N * cfg["pixel"])
    rng = np.random.default_rng([cfg["seed"], N, 999, 0])
    Zk = fields.white_noise_ft(rng, cfg["calib_maps"], grid)
    P = _spectrum(spectra.TH0, None)
    xk = Zk * fields._amp(P, grid)
    if field == "lognormal":
        x = fields.lognormal_from_gaussian(sfft.irfft2(xk, s=(N, N)), fields.gaussian_variance(P, grid))
        xk = sfft.rfft2(x)
    return summaries.calibrate_reference(xk, grid, spec)


def run_cell(field, N, cfg, workers=1, settings=None):
    t0 = time.time()
    spec = make_spec(N, cfg)
    mean, std = calibrate(field, N, cfg, spec)
    spec = spec.with_reference(mean, std)
    settings = settings or build_settings(cfg, N)
    nb = cfg["n_sims"] // cfg["batch"]
    tasks = [(field, N, cfg, settings, spec, i, cfg["batch"], 0) for i in range(nb)]
    if workers > 1:
        for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            os.environ[v] = "1"
        with ProcessPoolExecutor(max_workers=workers) as ex:
            res = list(ex.map(_batch, tasks))
    else:
        res = [_batch(t) for t in tasks]
    res.sort(key=lambda r: r[0])
    names = [s[0] for s in settings]
    arrays = {k: np.stack([np.concatenate([r[1][nm][k] for r in res]) for nm in names]) for k in SUMMARY_NAMES}
    return {"arrays": arrays, "settings": names, "ref": (mean, std), "edges": spec.edges, "wall_time_s": time.time() - t0}


def time_per_map(field, N, cfg, n=8, repeats=2):
    """Seconds per map for one setting: white noise, field generation (+ exponentiation) and all three summaries."""
    spec = make_spec(N, cfg)
    mean, std = calibrate(field, N, dict(cfg, calib_maps=8), spec)
    spec = spec.with_reference(mean, std)
    one = [("fid", tuple(spectra.TH0), None)]
    _batch((field, N, cfg, one, spec, 0, n, 1))  # warm-up (FFT plans, caches)
    t = time.time()
    for r in range(repeats):
        _batch((field, N, cfg, one, spec, r + 1, n, 1))
    return (time.time() - t) / (repeats * n)


def analyze_cell(field, N, run, cfg, B=300, seed=7):
    """First-order geometry from the simulations, with bootstrap intervals.

    Returns (table, boot): one table row per (summary, alternative profile), and boot[summary] of shape
    (B, n_profiles, len(geometry.METRICS)). The resampled seeds are the same for every summary, so intervals on
    ratios between summaries are paired.
    """
    import pandas as pd

    names, h = run["settings"], np.asarray(cfg["h"], float)
    at = {nm: i for i, nm in enumerate(names)}
    rows, boots = [], {}
    for summ in SUMMARY_NAMES:
        a = run["arrays"][summ]
        s_fid = a[at["fid"]]
        s_pm = np.stack([np.stack([a[at[f"p{i}-"]], a[at[f"p{i}+"]]]) for i in range(2)])
        s_alt = {p: a[at[p]] for p in cfg["profiles"]}
        est = geometry.estimate_geometry(s_fid, s_pm, h, s_alt)
        boot = geometry.bootstrap_geometry(s_fid, s_pm, h, s_alt, B, np.random.default_rng([seed, N]))
        boots[summ] = np.stack([boot[p] for p in cfg["profiles"]], axis=1)
        half = None
        if "p0+h2" in at:
            s_pm2 = np.stack([np.stack([a[at[f"p{i}-h2"]], a[at[f"p{i}+h2"]]]) for i in range(2)])
            half = geometry.estimate_geometry(s_fid, s_pm2, h / 2, s_alt)
        for p, g in est.items():
            row = dict(field=field, N=N, summary=summ, profile=p, d_eff=g.d_eff, b_lnA=g.b[0], b_n=g.b[1], lam=g.lam,
                       gamma2=g.gamma2, gamma2_M=g.gamma2_M, gamma2_h2=half[p].gamma2 if half else np.nan)
            for m in ("lam", "gamma2", "gamma2_M"):
                col = boot[p][:, geometry.METRICS.index(m)]
                lo, hi = np.nanpercentile(col, [2.5, 97.5]) if np.isfinite(col).any() else (np.nan, np.nan)
                row[f"{m}_lo"], row[f"{m}_hi"] = lo, hi
            rows.append(row)
    return pd.DataFrame(rows), boots
