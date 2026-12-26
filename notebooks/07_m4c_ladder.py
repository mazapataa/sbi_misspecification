# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: msbi
#     language: python
#     name: msbi
# ---

# %% [markdown]
# # 07. M4c: a likelihood ladder for estimator (a)
#
# Labels: **SOURCED**, **INFERRED**, **SPECULATIVE**. Loads `results/summary/m4c_ladder.csv` (`scripts/run_ladder.py`, `msbi.ladder`).
#
# **Two anomalies, one hypothesis (INFERRED, pre-registered in CLAUDE.md §3e).** (1) The (a)-versus-(b) floor of 0.11–0.16 at σ_G² = 0; (2) the S5 exact-likelihood control at N = 64, 6.6–6.9% and independent of the template amplitude. *Hypothesis:* estimator (a) is exact only for a Gaussian summary likelihood with θ-independent covariance; the binned PS of a Gaussian field is gamma-distributed per bin with variance ∝ P(θ)², which matters most in the low bins with 8–20 modes, and S5's bump at k = 1 weights those bins heavily at N = 64.
# *Assumption source:* Yantovski-Barth et al. 2026, Sec. 2, states that the estimator is exact for a Gaussian likelihood (SOURCED in the proposal). That the covariance must be θ-independent could **not be verified** (the paper could not be retrieved on 27 Dec 2026); it follows from our own derivation (CLAUDE.md §3e).
#
# **Ladder** (64² PS geometry, lattice-binned, S1, S2, S4, S5 at ×1, 80,000 forward simulations, 3 seeds):
# L0 s ~ N(m(θ), C₀) with C₀ fixed at θ₀; L1 s ~ N(m(θ), C(θ)), C(θ) = diag(μ_b(θ)²/n_b); L2 the per-bin gamma likelihood; L2-merged: L2 with bins merged to ≥ 32 modes.
# Run in two variables: `raw` (P̂_b, as specified) and `log` (ln P̂_b, what the NPEs take; there the gamma variance is θ-independent, so L1 = L0).
# **References for the error of (a):** (i) the rung's own linear projection b_ref = F⁻¹JᵀC₀⁻¹Δ (what "b_lin" means for that likelihood); (ii) the exact derivative of the exact posterior mean (finite differences of the importance-weighted mean), which is what (a) targets; (iii) the per-mode lattice b_lin (θ units).
# **Pre-registered reading:** the hypothesis holds if L0 shows (a) at Monte Carlo level (≤ 1%) for every profile, the error appears at L1 and/or L2, and L2-merged brings S5 under 5%. If L0 already fails the cause is numerical; report and stop.

# %%
import numpy as np
import pandas as pd
from pathlib import Path

pd.set_option("display.width", 200)
root = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
d = pd.read_csv(root / "results" / "summary" / "m4c_ladder.csv")
cols = ["err_vs_exact_derivative", "err_vs_linear_projection", "err_vs_per_mode_blin"]
g = d.groupby(["variable", "rung", "profile"])[cols].agg(["mean", "std"]).round(4)
print(g.to_string())
print("\neffective sample size of the importance weights (min over runs):", int(d.ess.min()))

# %% [markdown]
# ## Reading (INFERRED, from the table)
# 1. **L0 passes at Monte Carlo level.** Against the exact derivative, which is what (a) targets: 0.4–1.1% (raw) and 0.4–1.1% (log). Against the rung's linear projection it is 1.5–2.2% (seed s.d. 0.4–1%): Monte Carlo noise plus the curvature of the exact posterior. The cause of the later errors is therefore not numerical, and the ladder continues.
# 2. **L1 (Gaussian, θ-dependent variance) gives large errors (raw: 18–25% for S1, S2, S5), but this is an artifact of that model**: the Gaussian score −(s − μ)/v(θ) has a θ-dependent slope in s, which estimator (a) (Cov(θ, C₀⁻¹μ(θ))) does not contain. The actual per-bin gamma likelihood (raw L2) is an exponential-family scale model whose score is linear in 1/μ(θ), and (a) is accurate to first order: 1.2–2.0%. So **the θ-dependent covariance of the true likelihood is not what carries the anomalies.**
# 3. **What does is the non-Gaussian shape of the *log*-binned spectrum at 8–20 modes per bin.** In the variable the NPEs use (log P̂, covariance θ-independent), the per-bin log-gamma gives 4.6% (S1), 4.9% (S2), 3.9% (S5) against the exact derivative (L2), and merging to ≥ 32 modes returns it to the L0 level (1.1–1.3%). **L2-merged brings S5 under 5%**, as pre-registered (1.3% against the exact derivative, 1.2% against its own projection).
# 4. **Caveat on the per-mode reference.** Against the per-mode lattice b_lin the merged-bin S5 error is 15%: merging bins to ≥ 32 modes discards the low-k information S5 lives on (the binned projection itself differs from the per-mode one), so this is a change of summary, not an estimator error. The original control's S5 failure (6.6–6.9% against the per-mode b_lin, N = 64) is the sum of the log-gamma shape effect (about 4–5%) and the binned-versus-per-mode difference (about 1.3%).
# 5. **Which step carries the floor?** In the log variable, L2's non-Gaussian shape (θ-independent covariance); in the raw variable, L1's θ-dependent covariance carries it only in the *Gaussian-with-varying-variance* model and not in the real gamma likelihood. So the pre-registered hypothesis holds in part: the Gaussian assumption (shape) explains the S5 failure and is cured by merging; the θ-independent-covariance part of it does not.
# 6. **The NPE floor is only partly explained.** The ladder explains about 4–5% of the 11–16% (a)-versus-(b) floor at σ_G² = 0; the rest is unexplained here (candidates, untested: the covariance estimated from 1,000 fiducial simulations, the 512 forward simulations used in M4, the NPE's own non-Gaussian posterior).
