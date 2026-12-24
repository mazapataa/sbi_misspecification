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
# # 05. WP2: amortized influence maps against the information-matched baselines (M4, DP2 evidence)
#
# Labels: **SOURCED**, **INFERRED**, **SPECULATIVE**. This notebook **loads** the runs of `scripts/run_wp2.py` (`configs/wp2_influence.yaml`); nothing is trained or simulated at scale here. The DP2 branch is **not** chosen here.
#
# ## Design (INFERRED from the plan; choices made while implementing are marked)
#
# - **Setting.** Fixed-pixel geometry, N ∈ {64, 128}, Gaussian and lognormal fields, summaries PS and wavelet ℓ1, posteriors = the 3-seed mixture ensembles trained on the wide prior (ln A ∈ [−1, 1], n ∈ [1, 3]). Inputs to the NPE are log(summary), so templates and influence maps live in that space.
# - **Cases.** 7 profiles (S1–S5, T1, O1) × 5 amplitude multipliers {0.25, 0.5, 1, 1.5, 2} × 5 θ₀ (drawn from ln A ∈ [−0.3, 0.3], n ∈ [1.7, 2.3], seed 20261226) per (field, N, summary). Pre-registered rule: a case counts only if θ† ± 4 posterior s.d. lies inside the prior, where θ† is the realized mean posterior mean under the alternative; excluded cases are counted below and kept in the table.
# - **Truth.** 200 paired realizations (alternative and training simulator, common seeds): b = mean[E_q(θ | x_alt) − E_q(θ | x_fid)] / σ, with σ the ensemble posterior s.d. at the reference summary. The paired difference removes the prior-shrinkage baseline of the NPE (the A1 bias) and most of the Monte Carlo noise; it is the *misspecification-induced* bias.
# - **Template.** Mean paired difference of K ∈ {1, 5, 25} runs of the alternative at θ_ref = θ₀ with common seeds (runs disjoint from the truth realizations).
# - **Methods, all with the same K runs:** `direct` (pass the K runs through the NPE), `fisher` (F⁻¹JᵀC⁻¹Δ̂_K with J from common-random-number central differences and the Hartlap-corrected fiducial C), `infl_a` (covariance estimator from 512 forward simulations at posterior samples, whitened by C), `infl_b` (central differences of the posterior mean, 2d evaluations × 2,000 samples).
# - **Error.** ‖b̂ − b‖ / ‖b‖ in σ units; "band" = 0.1 ≤ ‖b‖ ≤ 1 (‖·‖ the Euclidean norm over (ln A, n)). Intervals are 95% bootstrap percentiles over cases.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yaml
from pathlib import Path

from msbi import evidence, io, plotting, wp2

plotting.set_style()
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)
root = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
thr = yaml.safe_load((root / "configs" / "thresholds.yaml").read_text())
t, bands = wp2.load_m4(root / "results")
cases = t[(t.K == 25) & (t.method == "infl_a")].drop_duplicates(wp2.CASE)
print(f"{len(cases)} cases in {t.groupby(['field', 'N', 'summary']).ngroups} (field, N, summary) cells")

# %% [markdown]
# ## The prior rule: cases entering M4 and cases excluded
# Excluded cases are counted here and never dropped from the table (`included = False`). The rule is applied with the realized θ† and the ensemble posterior s.d.

# %%
ex = cases.groupby(["field", "N", "summary"]).agg(cases=("included", "size"), included=("included", "sum"))
ex["excluded"] = ex.cases - ex.included
ex["excluded %"] = (100 * ex.excluded / ex.cases).round(1)
print(ex.to_string())
print(f"\ntotal: {len(cases)} cases, {int(cases.included.sum())} included, {int((~cases.included).sum())} excluded ({100 * (~cases.included).mean():.1f}%)")
print("excluded by profile:", cases[~cases.included].profile.value_counts().to_dict())
inc = cases[cases.included]
band = inc[(inc.btrue_norm >= 0.1) & (inc.btrue_norm <= 1)]
print(f"included cases with 0.1 <= |b| <= 1: {len(band)} ({100 * len(band) / len(inc):.0f}%); |b| < 0.1: {int((inc.btrue_norm < 0.1).sum())}; |b| > 1: {int((inc.btrue_norm > 1).sum())}")

# %% [markdown]
# ## Positive control: the exact-likelihood influence map
# Estimator (a) with the exact likelihood of the binned Gaussian-field spectrum (Whittle posterior, exact Gamma forward simulations; no NPE) against the first-order absorbed shift ΠΔ (b_lin, θ units) of the per-mode lattice analysis. Template amplitude ×0.25 (first-order regime). The plan's bar: within 5%.

# %%
ctl = pd.DataFrame([{k: v for k, v in wp2.exact_control(N, p, 0.25, nf, seed=1).items() if k in ("N", "profile", "n_forward", "rel_err_vs_per_mode")}
                    for N in (64, 128) for p in ("S1", "S2", "S5") for nf in (512, 20000)])
print(ctl.pivot_table(index=["N", "profile"], columns="n_forward", values="rel_err_vs_per_mode").round(4).to_string())
print(f"\nwith 20,000 forward simulations: worst {ctl[ctl.n_forward == 20000].rel_err_vs_per_mode.max():.4f} (bar 0.05); with the 512 used in M4: worst {ctl[ctl.n_forward == 512].rel_err_vs_per_mode.max():.4f}")

# %% [markdown]
# ## Median relative error per method and K
# H2's thresholds (`configs/thresholds.yaml`): pass ≤ 0.25, fail > 0.5 on the median relative error for 0.1 ≤ |b| ≤ 1. Shown as numbers; the DP2 branch is not chosen here.

# %%
me = wp2.median_error_table(t)
me["median [95%]"] = me.apply(lambda r: f"{r['median']:.3f} [{r.lo:.3f}, {r.hi:.3f}]", axis=1)
for sub in ("band", "overall"):
    m = me[me["subset"] == sub]
    print(f"{sub} (n = {m.n_cases.iloc[0]} included cases)")
    print(m.pivot(index="method", columns="K", values="median [95%]").loc[["direct", "fisher", "infl_a", "infl_b"]].to_string()); print()
print("thresholds: pass <=", thr["h2_relative_error"]["pass_max"], " fail >", thr["h2_relative_error"]["fail_min"])

# %%
# the same band median by field type and summary (point estimates; K = 25 and K = 5)
b = inc[(inc.btrue_norm >= 0.1) & (inc.btrue_norm <= 1)][wp2.CASE]
tb = t[t.included].merge(b, on=wp2.CASE)
print(tb[tb.K.isin([5, 25])].pivot_table(index=["field", "summary"], columns=["method", "K"], values="rel_err", aggfunc="median").round(3).to_string())

# %%
fig, ax = plt.subplots(figsize=(6, 3.4))
for meth, mk in zip(["direct", "fisher", "infl_a", "infl_b"], "osv^"):
    m = me[(me["subset"] == "band") & (me.method == meth)].sort_values("K")
    ax.errorbar(m.K, m["median"], [m["median"] - m.lo, m.hi - m["median"]], marker=mk, capsize=2, label=meth)
ax.axhspan(0, thr["h2_relative_error"]["pass_max"], color="0.92", zorder=0); ax.axhline(thr["h2_relative_error"]["fail_min"], color="k", ls="--", lw=0.8)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("K paired runs"); ax.set_ylabel("median relative error (0.1 ≤ |b| ≤ 1)"); ax.legend(); plt.show()

# %% [markdown]
# **Reading the baselines (INFERRED; a property of the design).** The K template runs are *paired* with common seeds, so the difference of two runs is almost noise-free. Passing them through the NPE (`direct`) is therefore essentially the truth estimator itself with K realizations instead of 200: its error is small at K = 1 and it is the hardest baseline to beat. The Fisher formula uses the same K runs with the training simulator's J and C (information that the influence map's training also had). H2's matched-information comparison is defined with these paired runs; a setting with unpaired runs, where simulation noise matters, would give the direct baseline a real cost and is not tested here.
# `infl_a` and `infl_b` estimate the same map: `infl_b` is the finite-difference derivative of the NPE's posterior mean (exact for the map used), `infl_a` assumes a Gaussian likelihood with constant covariance.

# %% [markdown]
# ## Paired comparison with the baselines (median over cases of err(influence) − err(baseline); negative: the influence map is better)

# %%
rows = []
for K in (1, 5, 25):
    for a in ("infl_a", "infl_b"):
        for bsl in ("direct", "fisher"):
            rows.append(wp2.paired_difference(t, a, bsl, K))
pdiff = pd.DataFrame(rows)
pdiff["diff [95%]"] = pdiff.apply(lambda r: f"{r.median_diff:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]", axis=1)
print(pdiff.pivot_table(index=["a", "b"], columns="K", values="diff [95%]", aggfunc="first").to_string())

# %% [markdown]
# ## Sign agreement (components with |b_k| ≥ 0.1)

# %%
sg = wp2.sign_table(t)
sg["agreement [95%]"] = sg.apply(lambda r: f"{r.sign_agreement:.3f} [{r.lo:.3f}, {r.hi:.3f}]", axis=1)
print(sg.pivot(index="method", columns="K", values="agreement [95%]").loc[["direct", "fisher", "infl_a", "infl_b"]].to_string())
print("components counted:", int(sg.n_components.iloc[0]))

# %% [markdown]
# ## The two estimators of the influence map
# Estimator (a) assumes a Gaussian likelihood with constant covariance; estimator (b) differentiates the NPE's posterior mean and is exact for the map actually used. Their relative difference ‖I_a − I_b‖/‖I_b‖ per cell and θ₀, from the stored maps. The convergence check (`results/summary/m4_estimator_a_convergence.csv`) shows whether the difference is Monte Carlo noise or a bias.

# %%
rows = []
for d in io.list_runs(root / "results", "wp2inf"):
    r = io.load_run(d)
    for k in range(r.config["n_theta0"]):
        Ia, Ib = r.arrays[f"Ia_{k}"], r.arrays[f"Ib_{k}"]
        rows.append(dict(field=r.config["field"], N=r.config["N"], summary=r.config["summary"], theta0=k, rel_diff=np.linalg.norm(Ia - Ib) / np.linalg.norm(Ib)))
mapd = pd.DataFrame(rows)
print(mapd.groupby(["field", "N", "summary"]).rel_diff.agg(["median", "min", "max"]).round(3).to_string())
conv = root / "results" / "summary" / "m4_estimator_a_convergence.csv"
if conv.exists():
    print("\nforward-simulation convergence of estimator (a) towards (b):"); print(pd.read_csv(conv).round(3).to_string(index=False))

# %% [markdown]
# ## First-order-validity flag
# Flag: |I · r_obs| > max(0.25 |b̂|, floor), with r_obs = (I − JΠ)(mean observed deviation of the 200 realizations) and `floor` the largest |I · r| over 10 independent A1 sets of 200 realizations (the noise level), evaluated for each map (a and b; K = 25).
# **First order fails** (defined on the realized bias, independent of the flag): the noise-free template (mean paired difference of the 200 truth realizations) through the NPE's own local linearisation, the map b, misses ‖b‖ by more than 25%. (An earlier version defined failure through map a and so counted a's own error as failure.)

# %%
for which in ("b", "a"):
    ft = wp2.flag_table(t, which=which)
    print(f"flag from map {which}:"); print(ft.round(3).to_string(index=False)); print()

# %% [markdown]
# ## Scale-band decomposition of the predicted bias (estimator a, K = 25)
# PS: three contiguous thirds of the k bins (low, mid, high k); ℓ1: the four wavelet scales (smallest to largest). Mean share of Σ|part| per band, by profile, for included cases.

# %%
bd = bands.merge(inc[wp2.CASE + ["included"]], on=wp2.CASE)
bd = bd[bd.included]
bd["mag"] = np.hypot(bd.part_lnA, bd.part_n)
share = bd.assign(tot=bd.groupby(wp2.CASE).mag.transform("sum")).assign(share=lambda d: d.mag / d.tot)
for summ in ("ps", "l1"):
    s = share[share.summary == summ].pivot_table(index=["field", "profile"], columns="band", values="share").round(2)
    print(f"{summ}: share of the predicted-bias magnitude per band"); print(s.to_string()); print()

# %% [markdown]
# ## Residual overconfidence of the ensembles (carried into this table)
# The influence-map covariance estimator inherits the posterior s.d. A posterior s.d. too small by a factor s = 1/z_std scales the map by s² and b̂ by about s². The ensembles' z_std (std of (posterior mean − θ*)/posterior s.d. on 5,000 fresh simulations):

# %%
en = pd.read_csv(root / "results" / "summary" / "npe_ensemble.csv")
zs = en[["z_std_lnA", "z_std_n"]].to_numpy()
print(en[["field", "N", "summary", "z_std_lnA", "z_std_n"]].round(3).to_string(index=False))
print(f"z_std range {zs.min():.3f}–{zs.max():.3f}: b̂ shrinks by up to {100 * (1 - 1 / zs.max() ** 2):.0f}% (typically {100 * (1 - 1 / np.median(zs) ** 2):.0f}%), inside the 25% tolerance.")
