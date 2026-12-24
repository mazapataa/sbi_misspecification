"""Neural posterior estimation on summaries with sbi, and its calibration checks.

Calibration (all on held-in test simulations, theta* ~ prior, x ~ simulator):
- SBC ranks of theta* among the posterior samples (uniform on 0..S for a calibrated posterior);
- HPD coverage: f_i = fraction of posterior samples with a higher density than theta*_i, i.e. the credibility level of the
  smallest HPD region containing theta*; coverage(c) = mean(f_i <= c) equals c for a calibrated posterior;
- TARP coverage (Lemos et al. 2023, arXiv:2302.03026): f_i = fraction of samples closer than theta*_i to a random reference
  point drawn from the prior (distances in prior-width units); coverage(c) = mean(f_i <= c).
"""
import time

import numpy as np
import torch
from sbi.inference import NPE
from sbi.utils import BoxUniform


def box_prior(lo, hi):
    return BoxUniform(torch.as_tensor(lo, dtype=torch.float32), torch.as_tensor(hi, dtype=torch.float32))


def train_npe(theta, x, prior, seed=0, density_estimator="maf", batch=200, lr=5e-4, stop_after_epochs=20, max_num_epochs=500,
              clip_max_norm=5.0, validation_fraction=0.1):
    """Train an NPE to convergence (early stopping on the validation loss). Returns (posterior, info)."""
    torch.manual_seed(seed)
    inf = NPE(prior=prior, density_estimator=density_estimator, show_progress_bars=False)
    t0 = time.time()
    de = inf.append_simulations(torch.as_tensor(theta, dtype=torch.float32), torch.as_tensor(x, dtype=torch.float32)).train(
        training_batch_size=batch, learning_rate=lr, stop_after_epochs=stop_after_epochs, max_num_epochs=max_num_epochs,
        clip_max_norm=clip_max_norm, validation_fraction=validation_fraction, show_train_summary=False)
    s = inf.summary
    info = {"epochs": len(s["validation_loss"]), "max_num_epochs": max_num_epochs, "train_time_s": time.time() - t0,
            "best_val_loss": float(np.min(s["validation_loss"])), "density_estimator": de}
    return inf.build_posterior(de), info


def sample_posterior(posterior, x, n, batch_x=100):
    """Posterior samples for each row of x: array (n, len(x), dim)."""
    x = torch.as_tensor(np.asarray(x), dtype=torch.float32)
    out = [posterior.sample_batched((n,), x=x[i:i + batch_x], show_progress_bars=False).numpy() for i in range(0, len(x), batch_x)]
    return np.concatenate(out, axis=1)


def calibration(posterior, theta, x, n_post=1000, lo=None, hi=None, seed=0, batch_x=100):
    """Posterior summaries and calibration statistics on the test simulations (theta*, x).

    Returns mean, sd (n, dim); ranks (n, dim) ints in 0..n_post; f_hpd, f_tarp (n,); z_std (dim,) = std of
    (mean - theta*) / sd, which is 1 for a calibrated posterior.
    """
    theta = np.asarray(theta, dtype=np.float32)
    x = torch.as_tensor(np.asarray(x), dtype=torch.float32)
    lo, hi = np.asarray(lo, dtype=np.float32), np.asarray(hi, dtype=np.float32)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    keys = ("mean", "sd", "ranks", "f_hpd", "f_tarp")
    out = {k: [] for k in keys}
    for i in range(0, len(x), batch_x):
        xb, tb = x[i:i + batch_x], torch.as_tensor(theta[i:i + batch_x])
        s = posterior.sample_batched((n_post,), x=xb, show_progress_bars=False)                    # (S, nb, dim)
        lp_s = posterior.log_prob_batched(s, xb, norm_posterior=False)                              # (S, nb)
        lp_t = posterior.log_prob_batched(tb[None], xb, norm_posterior=False)[0]                    # (nb,)
        out["f_hpd"].append((lp_s > lp_t[None]).float().mean(0).numpy())
        out["ranks"].append((s < tb[None]).sum(0).numpy())
        out["mean"].append(s.mean(0).numpy())
        out["sd"].append(s.std(0).numpy())
        ref = torch.as_tensor(lo + rng.random((len(tb), len(lo))).astype(np.float32) * (hi - lo))
        w = torch.as_tensor(hi - lo)
        d_s = (((s - ref[None]) / w) ** 2).sum(-1)
        d_t = (((tb - ref) / w) ** 2).sum(-1)
        out["f_tarp"].append((d_s < d_t[None]).float().mean(0).numpy())
    res = {k: np.concatenate(v) for k, v in out.items()}
    res["z_std"] = ((res["mean"] - theta) / res["sd"]).std(0)
    return res


def coverage(f, level):
    """Empirical coverage at a nominal level from credibility levels f_i."""
    return float(np.mean(np.asarray(f) <= level))


def coverage_report(f_hpd, f_tarp, n_test, tol=0.03, levels=(0.68, 0.95)):
    """Coverage at the nominal levels with binomial standard errors. `fail` is HPD coverage off by more than `tol` at any
    level (the acceptance criterion); `fail_tarp` is the same for TARP (reported alongside)."""
    rep = {}
    for lev in levels:
        tag = f"{int(round(100 * lev))}"
        rep[f"hpd{tag}"], rep[f"tarp{tag}"] = coverage(f_hpd, lev), coverage(f_tarp, lev)
        rep[f"se{tag}"] = float(np.sqrt(lev * (1 - lev) / n_test))
    rep["fail"] = bool(any(abs(rep[f"hpd{int(round(100 * l))}"] - l) > tol for l in levels))
    rep["fail_tarp"] = bool(any(abs(rep[f"tarp{int(round(100 * l))}"] - l) > tol for l in levels))
    return rep


class EnsemblePosterior:
    """Equal-weight mixture of member posteriors (the 3 seeds of one configuration).

    Samples are split evenly between the members; the mixture log-density is logsumexp of the members' (unnormalised) densities
    minus log k. With the prior wide compared with the posteriors, the truncation mass is ~1 for every member."""

    def __init__(self, members):
        self.members = list(members)

    def sample_batched(self, sample_shape, x, **kw):
        S, k = int(sample_shape[0]), len(self.members)
        sizes = [S // k + (i < S % k) for i in range(k)]
        return torch.cat([m.sample_batched((n,), x=x, **kw) for m, n in zip(self.members, sizes) if n > 0], dim=0)

    def log_prob_batched(self, theta, x, **kw):
        lp = torch.stack([m.log_prob_batched(theta, x, **kw) for m in self.members])
        return torch.logsumexp(lp, dim=0) - float(np.log(len(self.members)))


def load_posterior(run_dir, prior):
    from sbi.inference.posteriors import DirectPosterior
    return DirectPosterior(posterior_estimator=torch.load(run_dir / "model.pt", weights_only=False), prior=prior)
