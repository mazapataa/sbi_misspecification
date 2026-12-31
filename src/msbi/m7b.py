"""M7b (CLAUDE.md sec. 3l): development candidate profiles for the domain x theta-dependence design, and a simulator that supports them.

Four DEV profiles (configs/m7b_dev.yaml; nothing here refers to the sealed held-out family):
  Kb  k-space, built to be theta-independent:  Delta ln P = a exp(-(ln k - ln 1.0)^2 / (2 * 0.3^2)).
  Ks  k-space, built to be theta-dependent:    Delta ln P = ln(1 - a x / (1 + x)), x = (k / kb)^2, kb = 0.5 exp(beta ln A), beta = 1
      (ln A of the map's own theta: a suppression whose scale moves with the amplitude).
  Pc  pixel: boxcar smoothing of width w pixels on the final map, defined as the continuous w-pixel box convolution of the
      band-limited map: Fourier transfer sinc(w f_x) sinc(w f_y) (f in cycles per pixel). This is not the discrete w-pixel average
      (Dirichlet kernel), under which w = 1 would be the identity; here w = 1 is the pixel-window-like mild smoothing. Strength = w.
  Pt  pixel: saturation x -> c tanh((x - mean) / c) + mean on the final map (per-map mean subtracted and added back), with c a FIXED
      number = factor x the mean per-map pixel s.d. of base maps at theta0 = (0, 2) (field x N); the strength parameter is the factor.
"Final map" = the map the summary sees (for lognormal fields after exponentiation and mean normalisation), as in M7 reading I-2.

`summaries_all` mirrors m7.summaries_at (same seeds [seed, N, tag, batch index], same batches), returns every summary of one map set,
and reproduces m7.summaries_at bitwise for the base simulator and the M7 profiles (tests/test_m7b.py), so base and alternative runs
at the same theta and tag are paired.
"""
import numpy as np
import scipy.fft as sfft

from msbi import fields, simulate, summaries

KSPACE = ("Kb", "Ks")
PIXEL = ("Pc", "Pt")
PROFILES = KSPACE + PIXEL
KB_CENTER, KB_WIDTH = 1.0, 0.3
KS_K0, KS_BETA = 0.5, 1.0


def kspace_dlnP(name, k, theta, a):
    """Delta ln P (n, *k.shape) for the rows of theta (n, 2) at wavenumbers k (> 0)."""
    k = np.asarray(k, float)
    n = len(theta)
    if name == "Kb":
        return np.broadcast_to(a * np.exp(-(np.log(k) - np.log(KB_CENTER)) ** 2 / (2 * KB_WIDTH ** 2)), (n,) + k.shape)
    if name == "Ks":
        kb = KS_K0 * np.exp(KS_BETA * np.asarray(theta, float)[:, 0])
        x = (k[None] / kb.reshape((n,) + (1,) * k.ndim)) ** 2
        return np.log1p(-a * x / (1 + x))
    raise KeyError(name)


def boxcar(maps, w):
    """Continuous w-pixel box smoothing (Fourier transfer sinc(w f_x) sinc(w f_y)) of maps (..., N, N); preserves the mean."""
    maps = np.asarray(maps, float)
    N = maps.shape[-1]
    fy, fx = np.fft.fftfreq(N), np.fft.rfftfreq(N)
    H = np.sinc(w * fy)[:, None] * np.sinc(w * fx)[None, :]
    return sfft.irfft2(sfft.rfft2(maps) * H, s=(N, N))


def saturate(maps, c):
    maps = np.asarray(maps, float)
    m = maps.mean(axis=(-2, -1), keepdims=True)
    return c * np.tanh((maps - m) / c) + m


def pixel_op(name, maps, strength, c_ref=None):
    if name == "Pc":
        return boxcar(maps, strength)
    if name == "Pt":
        if c_ref is None:
            raise ValueError("Pt needs c_ref (the mean per-map pixel s.d. of base maps at theta0)")
        return saturate(maps, strength * c_ref)
    raise KeyError(name)


class Operator:
    """A generic discrepancy operator for summaries_all (M7b stage 4). domain "k": dlnP(k, theta) -> (n, *k.shape), applied to ln P of the
    map's own theta; domain "pixel": apply(maps) on the final map (the map the summary sees; M7 reading I-2)."""

    def __init__(self, name, domain, fn):
        if domain not in ("k", "pixel"):
            raise ValueError(domain)
        self.name, self.domain, self._fn = name, domain, fn

    def dlnP(self, k, theta):
        return self._fn(k, theta)

    def apply(self, maps):
        return self._fn(maps)

    def __repr__(self):
        return f"Operator({self.name}, {self.domain})"


# generic families (parameters come from a config; none of them is specific to one profile)
def dlnP_tanh(k, theta, a, k0, width):
    """a tanh(ln(k / k0) / width), the same for every theta."""
    k = np.asarray(k, float)
    return np.broadcast_to(a * np.tanh(np.log(k / k0) / width), (len(theta),) + k.shape)


def dlnP_gauss_lnk(k, theta, a, kc0, width, beta_n=0.0, n0=2.0):
    """a exp(-(ln k - ln kc)^2 / (2 width^2)) with kc = kc0 exp(beta_n (n - n0)), n the map's own spectral index (beta_n = 0: fixed centre)."""
    k = np.asarray(k, float)
    kc = kc0 * np.exp(beta_n * (np.asarray(theta, float)[:, 1] - n0))
    lk = np.log(k)[None] - np.log(kc).reshape((len(theta),) + (1,) * k.ndim)
    return a * np.exp(-lk ** 2 / (2 * width ** 2))


def binomial_smooth(maps, passes):
    """`passes` applications of the separable periodic binomial kernel [1, 2, 1] / 4 along both axes; preserves the mean."""
    x = np.asarray(maps, float)
    for _ in range(int(passes)):
        for ax in (-2, -1):
            x = 0.25 * np.roll(x, 1, axis=ax) + 0.5 * x + 0.25 * np.roll(x, -1, axis=ax)
    return x


def bright_mask(maps, u):
    """Pixels with x > u are set to the map's mean computed before masking (per map); u a fixed number."""
    x = np.array(maps, float)
    m = np.broadcast_to(x.mean(axis=(-2, -1), keepdims=True), x.shape)
    hit = x > u
    x[hit] = m[hit]
    return x


def summaries_all(field, N, cfg, thetas, tag, profile=None, amp=1.0, spec=None, c_ref=None, names=("ps", "l1")):
    """{summary: log summary (n, d)} of one map per row of thetas; profile None, an M7 profile (simulate._profile) or one of PROFILES.
    Seeds as m7.summaries_at, so calls with the same thetas and tag are paired whatever the profile."""
    thetas = np.asarray(thetas, dtype=float)
    spec = spec if spec is not None else simulate.make_spec(N, cfg)
    grid = fields.Grid(N, N * cfg["pixel"])
    kmag, w_full, _ = fields._rlayout(N, grid.L)
    kpos = np.where(kmag > 0, kmag, 1.0)
    lnk = np.log(kpos)
    is_op = isinstance(profile, Operator)
    if profile is None or is_op or profile in PROFILES:
        prof = None
    else:
        prof = simulate._profile(profile, N, cfg["pixel"], cfg["kmax"], amp, cfg.get("analysis_kmin"))
    dprof = 0.0 if prof is None else np.asarray(prof(kpos), dtype=float)
    out = {s: [] for s in names}
    b = cfg["batch"]
    for index, i in enumerate(range(0, len(thetas), b)):
        th = thetas[i:i + b]
        rng = np.random.default_rng([cfg["seed"], N, tag, index])
        Zk = fields.white_noise_ft(rng, len(th), grid)
        if is_op:
            d = profile.dlnP(kpos, th) if profile.domain == "k" else 0.0
        else:
            d = kspace_dlnP(profile, kpos, th, amp) if profile in KSPACE else dprof
        pix = (lambda m: profile.apply(m)) if (is_op and profile.domain == "pixel") else \
              ((lambda m: pixel_op(profile, m, amp, c_ref)) if (not is_op and profile in PIXEL) else None)
        P = np.exp(th[:, 0, None, None] - th[:, 1, None, None] * lnk[None] + d)
        P[:, kmag == 0] = 0.0
        xk = Zk * np.sqrt(P * N**2 / grid.L**2)
        if field == "lognormal":
            s2 = (w_full[None] * P).sum((1, 2)) / grid.L**2
            x = fields.lognormal_from_gaussian(sfft.irfft2(xk, s=(N, N)), s2[:, None, None], cfg.get("lognormal_normalize", True))
            if pix is not None:
                x = pix(x)
            xk = sfft.rfft2(x)
        elif pix is not None:
            xk = sfft.rfft2(pix(sfft.irfft2(xk, s=(N, N))))
        s_ = summaries.summarize(xk, grid, spec)
        for k in names:
            out[k].append(s_[k])
    return {k: np.log(np.concatenate(v)) for k, v in out.items()}


def final_maps(field, N, cfg, thetas, tag):
    """The base simulator's final maps (n, N, N) with the seeds of summaries_all (used for Pt's c_ref)."""
    thetas = np.asarray(thetas, dtype=float)
    grid = fields.Grid(N, N * cfg["pixel"])
    kmag, w_full, _ = fields._rlayout(N, grid.L)
    lnk = np.log(np.where(kmag > 0, kmag, 1.0))
    out = []
    for index, i in enumerate(range(0, len(thetas), cfg["batch"])):
        th = thetas[i:i + cfg["batch"]]
        rng = np.random.default_rng([cfg["seed"], N, tag, index])
        Zk = fields.white_noise_ft(rng, len(th), grid)
        P = np.exp(th[:, 0, None, None] - th[:, 1, None, None] * lnk[None])
        P[:, kmag == 0] = 0.0
        xk = Zk * np.sqrt(P * N**2 / grid.L**2)
        x = sfft.irfft2(xk, s=(N, N))
        if field == "lognormal":
            s2 = (w_full[None] * P).sum((1, 2)) / grid.L**2
            x = fields.lognormal_from_gaussian(x, s2[:, None, None], cfg.get("lognormal_normalize", True))
        out.append(x)
    return np.concatenate(out)


def paired_template_all(field, N, cfg, theta_ref, tag, profile, amp, K=5, spec=None, c_ref=None, names=("ps", "l1")):
    """{summary: Delta_K (n, d)}: mean over K paired runs of (alternative - base) log summary at each reference theta (rows repeated K
    times in order, so seeds depend only on the row position and the tag)."""
    rep = np.repeat(np.asarray(theta_ref, float), K, axis=0)
    base = summaries_all(field, N, cfg, rep, tag, spec=spec, names=names)
    alt = summaries_all(field, N, cfg, rep, tag, profile, amp, spec=spec, c_ref=c_ref, names=names)
    return {k: (alt[k] - base[k]).reshape(len(theta_ref), K, -1).mean(1) for k in names}
