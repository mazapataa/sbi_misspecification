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
# # 06. M4b: the information-matched setting that was not tested
#
# Labels: **SOURCED**, **INFERRED**, **SPECULATIVE**. Loads the M4 runs (now with both template designs, seeded sampling) and the small tables in `results/summary/`. Pre-registrations are in PLAN.md (DP2 outcome) and CLAUDE.md §3d; the predictions below were written before the runs.
#
# **H2 as recorded at DP2.** *Accuracy clause: met* (map (b), direct and Fisher all ≤ 0.25 on the band and overall, paired templates). *Comparative clause, better than the information-matched baselines: not met against direct* (map (b) ties direct at K = 1 and 5; direct is better at K = 25; (b) beats Fisher by a statistically clear but practically small margin). The influence map is not described as more accurate than direct.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yaml
from pathlib import Path

from msbi import io, plotting, wp2

plotting.set_style()
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)
root = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
S = root / "results" / "summary"
thr = yaml.safe_load((root / "configs" / "thresholds.yaml").read_text())["h2_relative_error"]
tp, _ = wp2.load_m4(root / "results", design="paired")
tu, _ = wp2.load_m4(root / "results", design="unpaired")
print(f"{tp[(tp.K == 25) & (tp.method == 'infl_b')].included.sum()} included cases of 1,400 (4σ rule); same cases, same NPEs in both designs")

# %% [markdown]
# ## (a) Unpaired templates
# M_base = 1,000 base-simulator runs; K ∈ {1, 5, 25} alternative runs with **independent seeds**, so the template carries noise ~ C^{1/2}/√K. Same cases, all four methods.
# **Pre-registered analytic reference:** for a linear method the relative error is about 1/(|b|_σ √K), so the 0.25 bar needs |b|_σ ≳ 4/√K (4 at K = 1, 1.8 at K = 5, 0.8 at K = 25). **Pre-registered prediction:** no method meets 0.25 on the 0.1–1σ band at K ≤ 5 unpaired.

# %%
me = pd.read_csv(S / "m4b_median_error.csv")
me["median [95%]"] = me.apply(lambda r: f"{r['median']:.3f} [{r.lo:.3f}, {r.hi:.3f}]", axis=1)
for sub in ("band", "overall"):
    for d in ("paired", "unpaired"):
        m = me[(me["subset"] == sub) & (me.design == d)]
        print(f"{sub}, {d} (n = {m.n_cases.iloc[0]}):"); print(m.pivot(index="method", columns="K", values="median [95%]").loc[["direct", "fisher", "infl_a", "infl_b"]].to_string()); print()
bu = me[(me["subset"] == "band") & (me.design == "unpaired")]
print("prediction 'no method meets 0.25 on the 0.1–1σ band at K ≤ 5 unpaired':",
      "CONFIRMED" if (bu[bu.K <= 5]["median"] > thr["pass_max"]).all() else "NOT confirmed", f"(smallest median at K ≤ 5: {bu[bu.K <= 5]['median'].min():.3f}; at K = 25: {bu[bu.K == 25]['median'].min():.3f})")

# %% [markdown]
# Measured median relative error against |b|_σ, unpaired, with the pre-registered curve 1/(|b|√K) (evaluated at each bin's median |b|):

# %%
eb = pd.read_csv(S / "m4b_error_by_b_bin_unpaired.csv")
fig, axs = plt.subplots(1, 3, figsize=(12, 3.3), sharey=True)
for ax, K in zip(axs, (1, 5, 25)):
    g = eb[eb.K == K].reset_index(drop=True)
    x = np.arange(len(g))
    for meth, mk in zip(["direct", "fisher", "infl_a", "infl_b"], "osv^"):
        ax.plot(x, g[meth], marker=mk, label=meth, lw=0.8)
    ax.plot(x, g.curve, "k--", label="1/(|b|√K)"); ax.axhline(thr["pass_max"], color="0.5", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(g.bin.str.replace("100.0", "∞"), rotation=40, fontsize=7); ax.set_yscale("log"); ax.set_title(f"K = {K}"); ax.set_xlabel("|b|_σ bin")
axs[0].set_ylabel("median relative error"); axs[0].legend(fontsize=7); plt.tight_layout(); plt.show()
for K in (1, 5, 25):
    g = eb[eb.K == K]
    print(f"K = {K}: smallest |b| bin whose median error is ≤ 0.25 — " + ", ".join(f"{m}: {(g[g[m] <= 0.25].bin.iloc[0] if (g[m] <= 0.25).any() else 'none')}" for m in ("direct", "fisher", "infl_a", "infl_b")) + f"  (pre-registered requirement |b| ≳ {4 / np.sqrt(K):.1f})")

# %% [markdown]
# **A1 noise floor** (the real negative control): the distribution of b̂ for an A1 template (alternative = the base simulator, independent seeds), in σ units. The analytic per-component s.d. is 1/√K.

# %%
fl = pd.read_csv(S / "m4b_a1_noise_floor.csv")
print(fl.round(3).to_string(index=False))

# %% [markdown]
# ## (b) Flag v2: ‖b̂_direct − b̂_(b)‖ > 0.25 ‖b̂_(b)‖
# The gap between the full NPE response and its linearization is the second-order term. Genuine first-order failures are defined on the realized bias (the noise-free template through map (b) misses ‖b‖ by > 25%). **Decision rule (pre-registered):** if v2 does not reach hit rate ≥ 0.8 at ≤ 10% false alarms, the first-order flag fails as a diagnostic and is dropped from WP3.

# %%
fv = pd.read_csv(S / "m4b_flag_v2.csv")
fv1 = pd.read_csv(S / "m4_flag.csv"); fv1 = fv1[(fv1["subset"] == "all") & (fv1["map"] == "b")]
print("flag v1 (I·r against max(0.25|b̂|, A1 floor), map b, paired K = 25): hit %.3f [%.3f, %.3f], false alarm %.3f" % tuple(fv1[["hit_rate", "hit_lo", "hit_hi", "false_alarm"]].iloc[0]))
v = fv[fv["subset"] == "all"].copy()
v["hit [95%]"] = v.apply(lambda r: f"{r.hit_rate:.3f} [{r.hit_lo:.3f}, {r.hit_hi:.3f}]", axis=1); v["false alarm [95%]"] = v.apply(lambda r: f"{r.false_alarm:.3f} [{r.fa_lo:.3f}, {r.fa_hi:.3f}]", axis=1)
v["rule met"] = (v.hit_rate >= 0.8) & (v.false_alarm <= 0.10)
print(v[["design", "K", "n_fail", "n_cases", "hit [95%]", "false alarm [95%]", "rule met"]].to_string(index=False))

# %% [markdown]
# **Reading (INFERRED).** v2 meets the rule where the template is paired (hit rate 0.88–0.97, false alarms ≤ 5%), a large improvement over v1. In the unpaired setting, where the template noise was expected to cancel in the gap, it does not (hit rate about 0.4 at false alarms 6–10%): the noise enters b̂_direct and b̂_(b) through different paths. So v2 is usable only when noise-free (paired) templates are available, and fails as a diagnostic in the unpaired setting, the one a data analysis faces.

# %% [markdown]
# ## (c) Estimator (a) under non-Gaussianity
# N = 64, lognormal fields with Gaussian-field variance σ_G² ∈ {0.1, 0.3, 0.6, 1.0} (a fixed scale c on the Gaussian field before exponentiation, so ln A stays identifiable), and the Gaussian field (σ_G² = 0). One NPE per value (seed 0, wide prior). Map (a) with 20,000 forward simulations (2 repetitions) against map (b); and the predicted bias (a) − (b) for the paired template of S1, S2 and S4 at ×1. **Pre-registered expectation:** (a) − (b) → 0 at σ_G² = 0 and grows with σ_G².

# %%
sc = pd.read_csv(S / "m4b_nongaussian_scan.csv")
tab = sc.groupby(["summary", "sigma_G2"])[["map_rel_diff", "bias_rel_diff"]].mean().round(3).unstack("summary")
print(tab.to_string())
mono = {s: bool((sc[sc.summary == s].groupby("sigma_G2").map_rel_diff.mean().diff().dropna() > 0).all()) for s in ("ps", "l1")}
print("map difference increases monotonically with σ_G²:", mono)
print("floor at σ_G² = 0 (not zero):", sc[sc.sigma_G2 == 0].groupby("summary").map_rel_diff.mean().round(3).to_dict(), "; at σ_G² = 1.0:", sc[sc.sigma_G2 == 1.0].groupby("summary").map_rel_diff.mean().round(3).to_dict())
fig, ax = plt.subplots(figsize=(5.2, 3.2))
for s, mk in (("ps", "o"), ("l1", "s")):
    g = sc[sc.summary == s].groupby("sigma_G2").map_rel_diff.agg(["mean", "min", "max"])
    ax.errorbar(g.index, g["mean"], [g["mean"] - g["min"], g["max"] - g["mean"]], marker=mk, capsize=2, label=s)
ax.set_xlabel("σ_G² (lognormal Gaussian-field variance; 0 = Gaussian field)"); ax.set_ylabel("‖I_a − I_b‖ / ‖I_b‖"); ax.legend(); plt.show()

# %% [markdown]
# **Reading (INFERRED; rerun on per-map-normalized lognormal maps, 28 Dec 2026, m5-fix D1).** The disagreement between the Gaussian-likelihood estimator (a) and the NPE's own derivative (b) now rises only weakly with the non-Gaussianity of the field. Map difference: PS 0.155 → 0.295 and ℓ1 0.113 → 0.144 from σ_G² = 0 to 1 (monotone for PS, flat to within noise for ℓ1); predicted-bias difference: PS 0.16 → 0.19, ℓ1 0.08 → 0.13. Before the fix (tag `m4b`) the same scan gave 0.68 and 0.94 (maps) and 1.04 and 1.36 (predicted bias) at σ_G² = 1, so the curve shrank by a factor 2–10. INFERRED: most of the earlier growth came from the simulator artifact (mean(ln x) = −σ²(θ)/2, a noise-free function of θ), not from non-Gaussianity of the likelihood. The expectation "→ 0 at σ_G² = 0" still holds only up to the floor of 0.11–0.16, and the expectation "grows with σ_G²" now holds weakly for PS and not clearly for ℓ1 (two repetitions per point).

# %% [markdown]
# ## (d) Exact-likelihood control, S5 at N = 64
# 6.3% at 20,000 forward simulations against the 5% bar. With 80,000 and 320,000 forward simulations, and across template amplitudes:

# %%
ec = pd.read_csv(S / "m4b_exact_control_S5.csv")
print(ec.groupby(["N", "n_forward"]).agg(mean_error=("rel_err_vs_per_mode", "mean"), seed_sd=("rel_err_vs_per_mode", "std"), vs_binned_linear=("rel_err_vs_binned_linear", "mean"), binned_vs_per_mode=("binned_vs_per_mode", "mean")).round(4).to_string())
print("\nS5, N = 64, 80,000 forward simulations, by template amplitude (second-order template error would scale with amplitude):")
print(pd.read_csv(S / "m4b_exact_control_S5_amplitude.csv").round(4).to_string(index=False))

# %% [markdown]
# **Reading (INFERRED, with the evidence).** The error does *not* fall with more forward simulations (6.9% at 80,000, 6.6% at 320,000, seed-to-seed s.d. down to 0.002), so it is not Monte Carlo noise: S5 at N = 64 is the control's one known failure by the letter of the 5% bar (N = 128 passes, 1.9–2.2%). It is also independent of the template amplitude (6.9% from ×0.02 to ×1), so it is **not** a second-order template error, which would grow with amplitude. It persists against the binned-linear projection of the same template (5.5%), while the binned-versus-per-mode projection differs by only 1.3%. The remaining candidate is the Gaussian-likelihood assumption of estimator (a) for log-spectra of the lowest bins (8–20 modes, skewed Gamma estimates), which S5's bump at k = 1 (near 2k_f = 0.49) weights heavily (59% of its predicted bias sits in the low-k band); this is untested.

# %% [markdown]
# ## (e) Housekeeping
# **Seeded sampling.** Posterior sampling is seeded; the M4 table was regenerated (counts differ slightly from the earlier unseeded run, e.g. 59 genuine first-order failures instead of 67, and the v1 hit rate is 0.14 instead of 0.24, which shows how unstable the v1 rate is).
# **DP1 power check, the cells at 0.028 and 0.072** (Mahalanobis, PS): both are Gaussian, N = 64; S1 (0.028) and S5 (0.072); S2 (0.031) and S3 (0.034) also lie below 0.035. The null critical value and the power run use the same C (one fiducial covariance of 2,000 simulations, Hartlap-corrected) and the same μ₀. The mean-shift part of the statistic is 0.02–0.07 on 13 degrees of freedom; the deviation comes from the *covariance change* under the alternative: the mean of T under the alternative is 0.92–0.94 of the null for the suppression profiles (variance suppressed, rate 0.03) and 1.04 for S5 (rate 0.07). Report only; the DP1 verdict is unchanged.

# %%
print(pd.read_csv(S / "wp1_power_cells_diagnostic.csv").round(3).to_string(index=False))

# %% [markdown]
# **Secondary sensitivity analysis: inclusion at θ† ± 3σ** (the 4σ rule stays primary, as pre-registered).

# %%
inc = pd.read_csv(S / "m4b_inclusion_3sigma_vs_4sigma.csv")
print(inc.to_string(index=False)); print(f"\ntotal included: 4σ {inc.included_4sigma.sum()} of {inc.cases.sum()}; 3σ {inc.included_3sigma.sum()}")
sn = pd.read_csv(S / "m4b_sensitivity_3sigma.csv")
for lab, g in sn.groupby("subset", sort=False):
    x = g.pivot(index="method", columns="K", values="median").loc[["direct", "fisher", "infl_a", "infl_b"]]
    print(f"\n{lab} (band cases: {g.n_cases.iloc[0]}); ranking at K = 25: {list(x[25].sort_values().index)}"); print(x.round(3).to_string())

# %% [markdown]
# **Reading (INFERRED; normalized maps).** On the retrained lognormal NPEs the posteriors are narrower (ln A posterior s.d. −25% to −58%), so the 4σ rule keeps 171–175 of the 175 cases per lognormal cell (before the fix it removed 65–75% at N = 64: 199 of the 245 excluded cases had shifts below 0.1 because the posterior was wide). The 3σ and 4σ subsets are therefore nearly identical and the method ranking at K = 25 (direct < map (b) < Fisher < map (a)) is the same in both; the pre-fix sensitivity analysis is at tag `m4b`.

# %% [markdown]
# ## Gaussian N = 128 PS over-coverage (Decision 3)
# Seed 0 retrained with twice the early-stopping patience (40 epochs), against the original, on independent 5,000-simulation sets; and the ensemble on two further sets.

# %%
print("single NPE, seed 0, same independent set:"); print(pd.concat([pd.read_csv(S / "npe_patience_old.csv").assign(version="patience 20"), pd.read_csv(S / "npe_patience_new.csv").assign(version="patience 40")])[["version", "hpd68", "hpd95", "tarp68", "tarp95"]].to_string(index=False))
print("\noriginal seeds and ensemble on two further sets:"); print(pd.read_csv(S / "npe_patience_ensemble_check.csv").to_string(index=False))

# %% [markdown]
# **Reading (INFERRED).** The retrained seed 0 (HPD68 0.669) is indistinguishable from the original on the same set (0.679). The over-coverage of this configuration is real and reproducible for the ensemble (HPD68 0.705 and 0.717 on two further independent sets, 0.708 earlier; HPD95 0.96) and mild for single seeds (0.686–0.709). Patience does not change it, so the trigger "moves into 0.66–0.70" is not met in the sense intended: it is accepted as a **documented conservative baseline** (the ensemble mixture widens the posterior slightly). Map (b) matched direct in this cell, so H2 is not affected.
