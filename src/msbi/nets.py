"""CNN compressor + conditional flow, trained end to end by maximum likelihood of theta (neural posterior estimation).

The compressor is the small CNN of reference/bench_cnn.py with a 16-dimensional output (66k parameters). The posterior q(theta | z) is a
zuko MAF on the 16-dimensional summary z = CNN(map). Input transform: asinh(x - 1) of the unit-mean lognormal map (monotone, keeps the
non-Gaussian information, compresses the heavy tail). theta is mapped to [-1, 1] by the prior box. Posterior objects expose the
`sample_batched` / `log_prob_batched` interface of `npe`, so the calibration and influence-map code is shared.
"""
import time

import numpy as np
import torch
import torch.nn as nn
import zuko


def make_cnn(out=16):
    return nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.GELU(), nn.MaxPool2d(2), nn.Conv2d(32, 32, 3, padding=1), nn.GELU(), nn.MaxPool2d(2),
                         nn.Conv2d(32, 64, 3, padding=1), nn.GELU(), nn.MaxPool2d(2), nn.Conv2d(64, 64, 3, padding=1), nn.GELU(),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, out))


def make_flow(features=2, context=16):
    return zuko.flows.MAF(features=features, context=context, transforms=5, hidden_features=(64, 64))


def prep(maps):
    """(n, N, N) unit-mean maps -> (n, 1, N, N) network input."""
    x = torch.as_tensor(np.asarray(maps), dtype=torch.float32) if not torch.is_tensor(maps) else maps.float()
    return torch.asinh(x - 1.0)[:, None]


class CnnPosterior:
    """q(theta | x) with x = maps (input='maps') or the 16-dim summary z (input='z'); a flow on z (no prior truncation: the
    prior is wide compared with the posteriors). Same interface as the sbi posteriors used elsewhere."""

    def __init__(self, cnn, flow, lo, hi, input="maps"):
        self.cnn, self.flow, self.input = cnn.eval(), flow.eval(), input
        self.c = torch.as_tensor((np.asarray(lo) + np.asarray(hi)) / 2, dtype=torch.float32)
        self.h = torch.as_tensor((np.asarray(hi) - np.asarray(lo)) / 2, dtype=torch.float32)

    def summary(self, x):
        with torch.no_grad():
            return self.cnn(prep(x)) if self.input == "maps" else torch.as_tensor(x, dtype=torch.float32)

    def sample_batched(self, sample_shape, x, **kw):
        with torch.no_grad():
            return self.flow(self.summary(x)).sample(tuple(sample_shape)) * self.h + self.c

    def log_prob_batched(self, theta, x, **kw):
        with torch.no_grad():
            return self.flow(self.summary(x)).log_prob((torch.as_tensor(theta, dtype=torch.float32) - self.c) / self.h)

    def summarizer(self):
        return self.summary


def train_cnn(maps, theta, lo, hi, seed=0, device="cpu", epochs=50, batch=128, lr=5e-4, val_frac=0.1, patience=None, log=print):
    """Train CNN + flow end to end for `epochs` passes over the training split (keeping the best validation checkpoint).
    Returns (cnn, flow, info) on the CPU. `patience` stops early after that many epochs without improvement."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = len(maps)
    idx = rng.permutation(n)
    nv = int(val_frac * n)
    va, tr = idx[:nv], idx[nv:]
    X = prep(maps)
    c = (np.asarray(lo) + np.asarray(hi)) / 2
    h = (np.asarray(hi) - np.asarray(lo)) / 2
    T = torch.as_tensor((np.asarray(theta) - c) / h, dtype=torch.float32)
    cnn, flow = make_cnn().to(device), make_flow().to(device)
    opt = torch.optim.Adam(list(cnn.parameters()) + list(flow.parameters()), lr=lr)
    best, best_state, bad, hist = np.inf, None, 0, []
    t0 = time.time()
    for ep in range(epochs):
        cnn.train(); flow.train()
        perm = tr[rng.permutation(len(tr))]
        tl = 0.0
        for i in range(0, len(perm), batch):
            b = perm[i:i + batch]
            loss = -flow(cnn(X[b].to(device))).log_prob(T[b].to(device)).mean()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(list(cnn.parameters()) + list(flow.parameters()), 5.0); opt.step()
            tl += loss.item() * len(b)
        cnn.eval(); flow.eval()
        with torch.no_grad():
            vl = float(np.mean([-flow(cnn(X[va[i:i + 500]].to(device))).log_prob(T[va[i:i + 500]].to(device)).mean().item() for i in range(0, len(va), 500)]))
        hist.append((tl / len(tr), vl))
        if vl < best:
            best, bad = vl, 0
            best_state = ({k: v.detach().cpu().clone() for k, v in cnn.state_dict().items()}, {k: v.detach().cpu().clone() for k, v in flow.state_dict().items()})
        else:
            bad += 1
        if (ep + 1) % 5 == 0 or ep == 0:
            log(f"  epoch {ep + 1}/{epochs}: train {tl / len(tr):.3f} val {vl:.3f} ({time.time() - t0:.0f} s)")
        if patience and bad >= patience:
            break
    cnn, flow = make_cnn(), make_flow()
    cnn.load_state_dict(best_state[0]); flow.load_state_dict(best_state[1])
    return cnn.eval(), flow.eval(), dict(epochs=len(hist), best_val=best, train_time_s=time.time() - t0, passes=len(hist) * len(tr), history=hist, device=device)
