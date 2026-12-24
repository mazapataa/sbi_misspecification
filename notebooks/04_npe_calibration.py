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
# # 04. NPE calibration (M3)
#
# Labels: **SOURCED**, **INFERRED**, **SPECULATIVE**. This notebook only **loads** the runs written by `scripts/train_npe.py` (`configs/wp2_npe.yaml`); nothing is trained here.
#
# ## What was trained
#
# 24 neural posterior estimators (sbi 0.28.1, MAF, trained to convergence with early stopping after 20 epochs without improvement, up to 500 epochs): summaries {PS, wavelet ℓ1} × fields {Gaussian, lognormal} × N ∈ {64, 128} × 3 seeds, 5×10⁴ simulations each at prior draws (box prior ±0.5 around θ₀ = (0, 2) in (ln A, n)), inputs log-transformed and z-scored by the flow.
# ℓ1 is the best fixed higher-order summary from M2 (it beats the peaks summary in the geometric-mean γ² on lognormal fields and carries at least as much information about (ln A, n)).
#
# ## Calibration measures (INFERRED; all on 1,000 held-in test simulations, θ* drawn from the prior)
#
# - **HPD coverage** (the acceptance criterion): f_i = fraction of posterior samples with higher density than θ*_i; coverage at level c is the fraction of tests with f_i ≤ c, equal to c for a calibrated posterior.
# - **TARP coverage** (Lemos et al. 2023, arXiv:2302.03026): the same with distances to a random reference point from the prior; reported alongside, less sensitive.
# - **SBC ranks** of θ* among 1,000 posterior samples, uniform on 0…1000 for a calibrated posterior.
# - The Monte Carlo standard error of a coverage at level c with 1,000 tests is √(c(1 − c)/1000): 0.0148 at 68% and 0.0069 at 95%, so the ±0.03 tolerance is 2.0 and 4.3 standard errors.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from msbi import io, plotting

plotting.set_style()
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
root = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
runs = [io.load_run(d) for d in io.list_runs(root / "results", "wp2npe")]
tab = pd.concat([r.table for r in runs], ignore_index=True).sort_values(["field", "N", "summary", "seed"]).reset_index(drop=True)
tol = runs[0].config["tolerance"]
print(f"{len(tab)} NPEs; tolerance ±{tol}")

# %% [markdown]
# ## Coverage table
#
# `hpd68`, `hpd95`: HPD coverage at the nominal levels; `z68`, `z95`: (coverage − level) in binomial standard errors; `fail`: HPD coverage off by more than the tolerance at either level.

# %%
tab["z68"] = (tab.hpd68 - 0.68) / tab.se68
tab["z95"] = (tab.hpd95 - 0.95) / tab.se95
cols = ["field", "N", "summary", "seed", "epochs", "hpd68", "hpd95", "z68", "z95", "tarp68", "tarp95", "sbc_ks_p_lnA", "sbc_ks_p_n", "z_std_lnA", "z_std_n", "fail", "fail_tarp"]
print(tab[cols].round(3).to_string(index=False))

# %%
fails = tab[tab.fail]
print(f"NPEs failing the ±{tol} HPD tolerance: {len(fails)} of {len(tab)}")
print(fails[["field", "N", "summary", "seed", "hpd68", "hpd95", "z68", "z95"]].round(3).to_string(index=False) if len(fails) else "none")
ft = tab[tab.fail_tarp]
print(f"\nNPEs whose TARP coverage is off by more than ±{tol} (reported, not the criterion): {len(ft)}")
print(ft[["field", "N", "summary", "seed", "tarp68", "tarp95"]].round(3).to_string(index=False) if len(ft) else "none")

# %% [markdown]
# ## Per configuration (mean over the 3 seeds) and posterior widths

# %%
agg = tab.groupby(["field", "N", "summary"]).agg(hpd68=("hpd68", "mean"), hpd95=("hpd95", "mean"), tarp68=("tarp68", "mean"), tarp95=("tarp95", "mean"),
                                                 epochs=("epochs", "mean"), post_sd_lnA=("post_sd_lnA", "mean"), post_sd_n=("post_sd_n", "mean"),
                                                 train_s=("train_time_s", "mean"), n_fail=("fail", "sum"))
print(agg.round(3).to_string())

# %% [markdown]
# ## Coverage curves (HPD) and SBC rank histograms

# %%
fig, axs = plt.subplots(2, 4, figsize=(13, 5.6), sharex=True, sharey=True)
levels = np.linspace(0, 1, 101)
for ax, ((field, N, summ), g) in zip(axs.ravel(), tab.groupby(["field", "N", "summary"])):
    for r in runs:
        c = r.config
        if (c["field"], c["N"], c["summary"]) == (field, N, summ):
            f = r.arrays["f_hpd"]
            ax.plot(levels, [(f <= l).mean() for l in levels], lw=1, label=f"seed {c['seed']}")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8); ax.fill_between(levels, levels - tol, levels + tol, color="0.9", zorder=0)
    ax.set_title(f"{field}, N={N}, {summ}", fontsize=9)
axs[0, 0].legend(fontsize=7); fig.supxlabel("nominal HPD level"); fig.supylabel("empirical coverage"); plt.tight_layout(); plt.show()

# %%
fig, axs = plt.subplots(2, 4, figsize=(13, 5.2), sharey=True)
for ax, ((field, N, summ), g) in zip(axs.ravel(), tab.groupby(["field", "N", "summary"])):
    ranks = np.concatenate([r.arrays["ranks"] for r in runs if (r.config["field"], r.config["N"], r.config["summary"]) == (field, N, summ)])
    for k, name in enumerate(["ln A", "n"]):
        ax.hist(ranks[:, k], bins=20, range=(0, 1000), histtype="step", density=True, label=name)
    ax.axhline(1 / 1000, color="k", lw=0.8, ls="--"); ax.set_title(f"{field}, N={N}, {summ}", fontsize=9)
axs[0, 0].legend(fontsize=7); fig.supxlabel("rank of θ* among 1,000 posterior samples (3 seeds pooled)"); plt.tight_layout(); plt.show()

# %% [markdown]
# ## Re-test on fresh independent test sets
#
# All 24 NPEs were evaluated on the same 1,000 test simulations, so their deviations are partly common-mode, and with ±0.03 equal to only 2.0 standard errors at 68%, a few failures are expected by chance. Each saved model was therefore re-tested on a fresh 2,000-simulation set (`scripts/npe_retest.py`, seed tag 101), and the NPE that failed on the first set also on 5,000 fresh simulations.

# %%
rt = pd.read_csv(root / "results" / "summary" / "npe_retest.csv")
print(f"fresh 2,000-simulation set: HPD failures {int(rt.fail.sum())} of {len(rt)} -> {rt[rt.fail][['field', 'N', 'summary', 'seed', 'hpd68', 'hpd95']].round(3).to_dict('records')}")
print(f"mean over the 24 NPEs: HPD68 {rt.hpd68.mean():.3f}, HPD95 {rt.hpd95.mean():.3f}, TARP68 {rt.tarp68.mean():.3f}, TARP95 {rt.tarp95.mean():.3f} "
      f"(first set: HPD68 {tab.hpd68.mean():.3f}, HPD95 {tab.hpd95.mean():.3f})")
big = pd.read_csv(root / "results" / "summary" / "npe_retest_5000.csv")
print("\nthe NPE that failed on the first set (gaussian, N = 64, PS, seed 1), on 5,000 fresh simulations:")
print(big[["field", "N", "summary", "seed", "n_test", "hpd68", "hpd95", "tarp68", "tarp95", "fail"]].round(3).to_string(index=False))
by = pd.concat([tab.assign(set="first (1,000)")[["field", "N", "summary", "hpd68", "hpd95", "set"]], rt.assign(set="fresh (2,000)")[["field", "N", "summary", "hpd68", "hpd95", "set"]]])
print("\nmean HPD coverage by configuration and test set:")
print(by.groupby(["field", "N", "summary", "set"]).mean().round(3).unstack("set").to_string())

# %% [markdown]
# **Reading (INFERRED).** The individual failures are not reproducible: the NPE that failed on the first set is within tolerance on 5,000 fresh simulations, and the fresh 2,000-simulation set flags three different NPEs, all at N = 64. What is reproducible is a small common under-coverage: mean HPD68 is 0.672 on the first set and 0.661 on the fresh one (nominal 0.68), and HPD95 is 0.94 (nominal 0.95), i.e. the NPEs are slightly overconfident, by about 0.01–0.02 at 68% and 0.01 at 95%, a little more at N = 64 (wider posteriors) than at N = 128. The per-NPE ±0.03 test has little power against an offset of this size.
# The plan's remedy for downstream use (PLAN M3) is an ensemble over the three seeds; it has not been applied or tested here.

# %% [markdown]
# ---
# # Wide-prior retraining and the 3-seed ensembles (decisions of 25 Dec 2026)
#
# The ±0.5 prior above was too small for M4 (pseudo-true shifts at amplitude ×2 reach |Δ ln A| = 0.28, |Δn| = 0.30; with θ₀ off-centre the posterior would pile up at the edge). The 24 NPEs were retrained on ln A ∈ [−1, 1], n ∈ [1, 3] (experiment `wp2npe2`; the ±0.5 runs above stay as the record). From now on calibration is judged on the **ensemble** (equal-weight mixture of the 3 seeds of a configuration) on 5,000 fresh prior-drawn simulations (s.e. 0.0066 at 68%): each configuration within ±0.02 of nominal at 68% and 95%, and the pooled offset across configurations within ±0.01. If the pooled criterion fails the offset is carried as a known baseline; no post-hoc variance inflation.

# %%
runs2 = [io.load_run(d) for d in io.list_runs(root / "results", "wp2npe2")]
tab2 = pd.concat([r.table for r in runs2], ignore_index=True)
print(f"{len(tab2)} wide-prior NPEs; epochs {tab2.epochs.min()}–{tab2.epochs.max()}; per-NPE ±0.03 test on its 1,000 simulations (noisy, 2.0 s.e. at 68%): "
      f"{int(tab2.fail.sum())} fail: {tab2[tab2.fail][['field', 'N', 'summary', 'seed', 'hpd68', 'hpd95']].round(3).to_dict('records')}")
ens = pd.read_csv(root / "results" / "summary" / "npe_ensemble.csv")
print(ens[["field", "N", "summary", "hpd68", "hpd95", "tarp68", "tarp95", "z_std_lnA", "z_std_n", "post_sd_lnA", "post_sd_n", "fail"]].round(3).to_string(index=False))
print(f"\nensemble criterion on {ens.n_test.iloc[0]} fresh prior-drawn simulations per configuration:")
print(f"  configurations within ±0.02 at both levels: {int((~ens.fail).sum())} of {len(ens)}; outside: {ens[ens.fail][['field', 'N', 'summary', 'hpd68', 'hpd95']].round(3).to_dict('records')}")
print(f"  pooled offset: HPD68 {ens.pooled_offset_hpd68.iloc[0]:+.4f}, HPD95 {ens.pooled_offset_hpd95.iloc[0]:+.4f} (criterion ±0.01) -> {'met' if ens.pooled_ok.iloc[0] else 'NOT met'}")
print(f"  TARP offsets (reported): 68% {(ens.tarp68 - 0.68).mean():+.3f}, 95% {(ens.tarp95 - 0.95).mean():+.3f}")

# %% [markdown]
# **Reading (INFERRED).** The ensemble removes the common overconfidence seen in the single NPEs (pooled HPD offsets are a few 10⁻³, inside ±0.01). The per-configuration criterion is met by 7 of 8; the exception errs on the *conservative* side (coverage above nominal, i.e. a posterior slightly wider than necessary), and is carried into M4 as a known property of that configuration. Any residual over- or under-confidence is inherited by the influence-map covariance estimator: a posterior s.d. off by a factor s scales the map by s² and b̂ (in posterior-s.d. units) by about s, so a 2% error moves b̂ by a few percent, inside the 25% tolerance.
