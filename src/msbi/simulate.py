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
def _profile(name, N, pixel, kmax, m, kmin=None):
    if name is None:
        return None
    if name == "O1":
        L = N * pixel
        return discrepancy.make_o1(L, kmax, "S5", m, bins=spectra.lattice(N, L, kmax, kmin).modes())
    return discrepancy.get(name, m)


def make_spec(N, cfg):
    lat = spectra.lattice(N, N * cfg["pixel"], cfg["kmax"], cfg.get("analysis_kmin"))
    s = cfg["summaries"]
    kw = {"nu_edges": tuple(s["nu_edges"])} if "nu_edges" in s else {}  # absent with quantile binning (set at calibration)
    return summaries.SummarySpec(edges=lat.bins(s["ps"]["n_bins"], s["ps"]["min_modes"]).edges,
                                 sigmas_pix=tuple(s["sigmas_pix"]), **kw)


def _spectrum(theta, prof, kmin_field=None):
    """P(k) = exp(theta0 - theta1 ln k + profile); zero below kmin_field (M2c high-pass: same k content at every N)."""
    th = np.asarray(theta)

    def P(k):
        lnP = th[0] - th[1] * np.log(k)
        out = np.exp(lnP if prof is None else lnP + prof(k))
        return out if kmin_field is None else np.where(k >= kmin_field * (1 - 1e-9), out, 0.0)
    return P


class CnnSpec:
    """Summary = the 16-dim output of a trained CNN (checkpoint at `path`); loaded lazily inside each worker (single-threaded).
    Used in place of a SummarySpec: `_batch` calls `.fn(maps)`."""

    def __init__(self, path):
        self.path, self._cnn = str(path), None

    def fn(self, maps):
        import torch
        from msbi import nets
        if self._cnn is None:
            torch.set_num_threads(1)
            self._cnn = nets.make_cnn()
            self._cnn.load_state_dict(torch.load(self.path)["cnn"])
            self._cnn.eval()
        with torch.no_grad():
            return np.concatenate([self._cnn(nets.prep(maps[i:i + 16].astype(np.float32))).numpy() for i in range(0, len(maps), 16)]).astype(float)

    def __getstate__(self):
        return {"path": self.path, "_cnn": None}


def ln_scale(N, cfg):
    """Fixed factor c applied to the Gaussian field before exponentiation, so that its variance at the fiducial is
    cfg['lognormal_sigma2'] (the non-Gaussianity scan of M4b). c = 1 (the standard lognormal field) when the key is absent."""
    if cfg.get("lognormal_sigma2") is None:
        return 1.0
    grid = fields.Grid(N, N * cfg["pixel"])
    return float(np.sqrt(cfg["lognormal_sigma2"] / fields.gaussian_variance(_spectrum(spectra.TH0, None, cfg.get("field_kmin")), grid)))


def _batch(args):
    field, N, cfg, settings, spec, index, n, seed_tag = args
    grid = fields.Grid(N, N * cfg["pixel"])
    rng = np.random.default_rng([cfg["seed"], N, seed_tag, index])
    Zk = fields.white_noise_ft(rng, n, grid)
    out = {}
    for name, theta, prof, *amp in settings:  # an optional 4th element sets the profile amplitude for that setting
        P = _spectrum(theta, _profile(prof, N, cfg["pixel"], cfg["kmax"], amp[0] if amp else cfg.get("amplitude", 1.0), cfg.get("analysis_kmin")),
                      cfg.get("field_kmin"))
        xk = Zk * fields._amp(P, grid)
        xmap = None
        if field == "lognormal":
            c = ln_scale(N, cfg)
            xmap = fields.lognormal_from_gaussian(c * sfft.irfft2(xk, s=(N, N)), c**2 * fields.gaussian_variance(P, grid), cfg.get("lognormal_normalize", True))
            xk = sfft.rfft2(xmap)
        if hasattr(spec, "fn"):
            out[name] = {"cnn": spec.fn(xmap if xmap is not None else sfft.irfft2(xk, s=(N, N)))}
        else:
            out[name] = summaries.summarize(xk, grid, spec)
    return index, out


def calibrate_spec(field, N, cfg):
    """The summary spec with its fixed peak-height unit: sigma-binned (mean/std of the sigma = 1 pixel fiducial field) or,
    with summaries.peaks_binning = quantile, thresholds at fixed quantiles of the fiducial peak heights. Independent maps."""
    spec = make_spec(N, cfg)
    grid = fields.Grid(N, N * cfg["pixel"])
    rng = np.random.default_rng([cfg["seed"], N, 999, 0])
    Zk = fields.white_noise_ft(rng, cfg["calib_maps"], grid)
    P = _spectrum(spectra.TH0, None, cfg.get("field_kmin"))
    xk = Zk * fields._amp(P, grid)
    if field == "lognormal":
        c = ln_scale(N, cfg)
        x = fields.lognormal_from_gaussian(c * sfft.irfft2(xk, s=(N, N)), c**2 * fields.gaussian_variance(P, grid), cfg.get("lognormal_normalize", True))
        xk = sfft.rfft2(x)
    if cfg["summaries"].get("peaks_binning", "sigma") == "quantile":
        return spec.with_peak_edges(summaries.peak_quantile_edges(xk, grid, spec, cfg["summaries"]["peak_probs"]))
    return spec.with_reference(*summaries.calibrate_reference(xk, grid, spec))


def run_cell(field, N, cfg, workers=1, settings=None, n_sims=None, seed_tag=0, spec=None):
    """Simulate `settings` for `n_sims` common seeds (tag `seed_tag` selects an independent set of seeds). `spec` overrides the summary
    (e.g. a CnnSpec)."""
    t0 = time.time()
    spec = spec if spec is not None else calibrate_spec(field, N, cfg)
    settings = settings or build_settings(cfg, N)
    nb = (n_sims or cfg["n_sims"]) // cfg["batch"]
    tasks = [(field, N, cfg, settings, spec, i, cfg["batch"], seed_tag) for i in range(nb)]
    if workers > 1:
        for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            os.environ[v] = "1"
        with ProcessPoolExecutor(max_workers=workers) as ex:
            res = list(ex.map(_batch, tasks))
    else:
        res = [_batch(t) for t in tasks]
    res.sort(key=lambda r: r[0])
    names = [s[0] for s in settings]
    keys = list(res[0][1][names[0]].keys())
    arrays = {k: np.stack([np.concatenate([r[1][nm][k] for r in res]) for nm in names]) for k in keys}
    return {"arrays": arrays, "settings": names, "ref": (getattr(spec, "ref_mean", None), getattr(spec, "ref_std", None)), "nu_edges": list(getattr(spec, "nu_edges", [])),
            "edges": getattr(spec, "edges", None), "wall_time_s": time.time() - t0}


def time_per_map(field, N, cfg, n=8, repeats=2):
    """Seconds per map for one setting: white noise, field generation (+ exponentiation) and all three summaries."""
    spec = calibrate_spec(field, N, dict(cfg, calib_maps=8))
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


def _prior_batch(args):
    field, N, cfg, thetas, spec, index, seed_tag, *extra = args
    want_maps = bool(extra and extra[0])
    grid = fields.Grid(N, N * cfg["pixel"])
    kmag, w_full, _ = fields._rlayout(N, grid.L)
    rng = np.random.default_rng([cfg["seed"], N, seed_tag, index])
    Zk = fields.white_noise_ft(rng, len(thetas), grid)
    lnk = np.log(np.where(kmag > 0, kmag, 1.0))
    P = np.exp(thetas[:, 0, None, None] - thetas[:, 1, None, None] * lnk[None])
    P[:, kmag == 0] = 0.0
    if cfg.get("field_kmin") is not None:
        P[:, kmag < cfg["field_kmin"] * (1 - 1e-9)] = 0.0
    xk = Zk * np.sqrt(P * N**2 / grid.L**2)
    x = None
    if field == "lognormal":
        c = ln_scale(N, cfg)
        s2 = c**2 * (w_full[None] * P).sum((1, 2)) / grid.L**2
        x = fields.lognormal_from_gaussian(c * sfft.irfft2(xk, s=(N, N)), s2[:, None, None], cfg.get("lognormal_normalize", True))
        xk = sfft.rfft2(x)
    if want_maps:
        return index, (x if x is not None else sfft.irfft2(xk, s=(N, N))).astype(np.float32)
    if hasattr(spec, "fn"):
        return index, {"cnn": spec.fn(x if x is not None else sfft.irfft2(xk, s=(N, N)))}
    return index, summaries.summarize(xk, grid, spec)


def prior_summaries(field, N, cfg, thetas, tag, workers=1, spec=None):
    """Summaries of one map simulated at each row of `thetas` (n, 2) = (ln A, n), batches of cfg['batch'] maps. Seeds are
    [seed, N, tag, batch index], so thetas equal to the fiducial reproduce `run_cell(..., seed_tag=tag)` exactly."""
    thetas = np.asarray(thetas, dtype=float)
    spec = spec if spec is not None else make_spec(N, cfg)
    b = cfg["batch"]
    tasks = [(field, N, cfg, thetas[i:i + b], spec, i // b, tag) for i in range(0, len(thetas), b)]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            res = list(ex.map(_prior_batch, tasks))
    else:
        res = [_prior_batch(t) for t in tasks]
    res.sort(key=lambda r: r[0])
    return {k: np.concatenate([r[1][k] for r in res]) for k in res[0][1].keys()}


def prior_maps(field, N, cfg, thetas, tag, workers=1):
    """The maps themselves (float32, (n, N, N); unit-mean lognormal fields) simulated at each row of `thetas`: same seeds and generator
    as `prior_summaries`, so summaries of these maps reproduce `prior_summaries` for the same tag."""
    thetas = np.asarray(thetas, dtype=float)
    b = cfg["batch"]
    tasks = [(field, N, cfg, thetas[i:i + b], None, i // b, tag, True) for i in range(0, len(thetas), b)]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            res = list(ex.map(_prior_batch, tasks))
    else:
        res = [_prior_batch(t) for t in tasks]
    res.sort(key=lambda r: r[0])
    return np.concatenate([r[1] for r in res])
