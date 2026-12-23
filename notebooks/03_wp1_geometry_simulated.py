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
# # 03. WP1 geometry by simulation: Gaussian and lognormal fields, three summaries
#
# Labels: **SOURCED**, **INFERRED**, **SPECULATIVE**. This notebook only **loads** the runs written by `scripts/run_wp1.py` (`configs/wp1_lognormal.yaml`); nothing is simulated here, and the sealed held-out files are never read.
#
# ## What was run
#
# - Fields: Gaussian and unit-mean lognormal (the discrepancy profiles act on the underlying Gaussian spectrum). Areas N = 64, 128, 256, 512 at a fixed pixel size 0.4; k ∈ [2k_f, 5].
# - Summaries (fixed a priori, not tuned): the binned power spectrum (bins with ≥ 8 modes); counts of local maxima of the 1-pixel-smoothed field in 9 height bins fixed in units of the fiducial std; the mean absolute value of 4 difference-of-Gaussian bands (σ = 1→2, 2→4, 4→8, 8→16 pixels).
# - Per cell: 2,000 fiducial maps; each alternative (S1–S5, T1, O1) and each parameter step (±0.05 in ln A and n) uses **the same 2,000 white-noise seeds**, so J (central differences) and Δ are paired differences. C is the fiducial covariance with the Hartlap correction (n ≥ 100 d).
# - First-order geometry of the summary: Π = (JᵀC⁻¹J)⁻¹JᵀC⁻¹, b = ΠΔ/σ, Δ⊥ = (I − JΠ)Δ, λ = Δ⊥ᵀC⁻¹Δ⊥ (C is the covariance of one map's summary, so the number of modes is already inside), γ² = λ/max b², γ²_M = λ/(ΔθᵀFΔθ). Intervals are 95% bootstrap percentiles (300 resamplings of the seeds, pairing kept; the same resampled seeds for every summary, so ratios between summaries are paired).

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from msbi import discrepancy, evidence, fields, geometry, io, plotting, spectra

plotting.set_style()
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
root = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
req130, req280 = evidence.thresholds()
df, boots, profiles = evidence.load_wp1(root / "results")
print(f"{len(df)} rows from {len(boots)} cells; requirements γ² ≥ {req130} (β = 0.5), {req280} (β = 0.9)")

# %% [markdown]
# ## The fields: the area scan also changes the lognormal field's non-Gaussianity
#
# **INFERRED (computed).** At fixed amplitude A = 1 and P = k⁻², the variance of the underlying Gaussian field grows with the box, because the k⁻² spectrum has a logarithmic infrared contribution. A bigger box therefore also means a more non-Gaussian lognormal field (pixel variance exp(σ²) − 1). The fixed peak-height unit follows it: once the std of the smoothed field exceeds 1, a non-negative field has no peaks below −1 std, and that column is empty (and dropped, `d_eff`) in the lognormal N = 512 peaks summary.

# %%
rows = []
for d in io.list_runs(root / "results", "wp1"):
    r = io.load_run(d)
    if r.config["field"] != "lognormal":
        continue
    N = r.config["N"]; g = fields.Grid(N, N * spectra.PIXEL)
    s2 = fields.gaussian_variance(lambda k: k**-2.0, g)
    d_eff = r.table.groupby("summary").d_eff.first().to_dict()
    rows.append(dict(N=N, sigma_g2=s2, pixel_var=np.expm1(s2), ref_std_1px=r.meta["peak_reference"][1], **{f"d_{k}": v for k, v in d_eff.items()}))
print(pd.DataFrame(rows).sort_values("N").round(3).to_string(index=False))

# %% [markdown]
# ## Checks on the estimator
#
# **(1) Gaussian field, power spectrum: simulation against the exact analytic geometry.** The binned PS of a Gaussian field has an exact covariance, so `geometry.analytic_ps_geometry` gives the value the simulation must reproduce. Fraction of the analytic values that fall inside the 95% bootstrap interval (about 0.95 expected):

# %%
rows = []
for N in [64, 128, 256, 512]:
    lat = spectra.lattice(N, N * spectra.PIXEL); gb = lat.bins()
    for p in ["S1", "S2", "S3", "S4", "S5", "T1", "O1"]:
        prof = discrepancy.make_o1(N * spectra.PIXEL, 5.0, "S5", 1.0, bins=lat.modes()) if p == "O1" else discrepancy.get(p)
        a = geometry.analytic_ps_geometry(gb, prof)
        s = df[(df.field == "gaussian") & (df.N == N) & (df.summary == "ps") & (df.profile == p)].iloc[0]
        rows.append(dict(N=N, profile=p, lam_an=a.lam, lam_sim=s.lam, lam_in=s.lam_lo <= a.lam <= s.lam_hi,
                         g2_an=a.gamma2, g2_sim=s.gamma2, g2_in=s.gamma2_lo <= a.gamma2 <= s.gamma2_hi))
chk = pd.DataFrame(rows)
meaningful = chk[chk.profile != "O1"]   # O1: b = 0 to first order, so gamma^2 is a ratio of noise
print(f"λ inside the interval: {chk.lam_in.mean():.2f} of {len(chk)};  γ² inside (S1–S5, T1): {meaningful.g2_in.mean():.2f} of {len(meaningful)}")
lam_rel = (meaningful.lam_sim / meaningful.lam_an - 1)
g2_rel = (meaningful.g2_sim / meaningful.g2_an - 1)[meaningful.g2_an > 1e-3]
print(f"λ_sim/λ_analytic − 1: mean {lam_rel.mean():+.3f}, median {lam_rel.median():+.3f}, largest |.| {lam_rel.abs().max():.3f};  γ²: mean {g2_rel.mean():+.3f}, largest |.| {g2_rel.abs().max():.3f}")
print(chk[chk.profile.isin(['S1', 'S5'])].round(4).to_string(index=False))

# %% [markdown]
# **(2) Step size.** γ² from central differences with h = 0.05 against h/2, for every cell with N ≤ 128 (the half step was only run there):

# %%
h2 = df[df.gamma2_h2.notna() & df.profile.isin(["S1", "S2", "S3", "S4", "S5"])]
rel = ((h2.gamma2 - h2.gamma2_h2).abs() / h2.gamma2)
absd = (h2.gamma2 - h2.gamma2_h2).abs()
print(f"{len(h2)} cases: median relative change {rel.median():.3g}, 90th percentile {rel.quantile(0.9):.3g}, max {rel.max():.3g}; largest absolute change in γ²: {absd.max():.3g}")
print("largest relative changes (all in the peaks summary under S1, where γ² ~ 1e-3 and J is noisy):")
print(h2.assign(rel=rel).sort_values("rel", ascending=False).head(3)[["field", "N", "summary", "profile", "gamma2", "gamma2_h2", "rel"]].round(5).to_string(index=False))

# %% [markdown]
# ## DP1 evidence: γ² and γ²_M against 130 and 280
#
# Baryon-like profiles S1–S5 (the pilot's family; H1 is about these). For each field × summary × area the table gives the profile with the largest γ², with its 95% interval, and the largest γ²_M. T1 and O1 are controls and are shown separately below.

# %%
t = evidence.dp1_table(df)
show = t.assign(γ2=lambda d: d.apply(lambda r: f"{r.gamma2:.3g} [{r.gamma2_lo:.2g}, {r.gamma2_hi:.2g}]", axis=1),
                γ2_M=lambda d: d.apply(lambda r: f"{r.gamma2_M:.3g} [{r.gamma2_M_lo:.2g}, {r.gamma2_M_hi:.2g}]", axis=1))
print(show[["field", "summary", "N", "profile", "γ2", "profile_M", "γ2_M", "reaches_130", "reaches_280"]].to_string(index=False))
print(f"\nlargest upper interval limit over all cells: γ² {t.gamma2_hi.max():.3g} ({t.gamma2_hi.max() / req130:.1%} of 130); γ²_M {t.gamma2_M_hi.max():.3g}")
print("cells whose point estimate reaches 130:", int(t.reaches_130.sum()), "| reaches 280:", int(t.reaches_280.sum()), "of", len(t))

# %%
fig = plotting.plot_gamma2_grid(df, req130, req280, col="gamma2"); plt.show()

# %%
fig = plotting.plot_gamma2_grid(df, req130, req280, col="gamma2_M"); plt.show()

# %% [markdown]
# ### Per profile, lognormal fields (γ² with 95% interval)

# %%
for summ in ("ps", "peaks", "l1"):
    g = df[(df.field == "lognormal") & (df.summary == summ) & df.profile.isin(["S1", "S2", "S3", "S4", "S5", "T1"])]
    p = g.assign(v=g.apply(lambda r: f"{r.gamma2:.3g} [{r.gamma2_lo:.2g}, {r.gamma2_hi:.2g}]", axis=1)).pivot(index="profile", columns="N", values="v")
    print(summ); print(p.to_string()); print()

# %% [markdown]
# ## The two clauses of H1 (computed mechanically; the DP1 branch is not chosen here)
#
# SOURCED (`reference/proposal.md` §4): H1 says γ² for smooth baryon-like discrepancies stays below 130 at every area for Gaussian fields with PS summaries, and that on lognormal fields at least one higher-order summary raises γ² by a factor of ten or more over the PS. It is *falsified* if no summary achieves the tenfold increase, or if the PS γ² on lognormal fields changes by more than a factor of two across areas.

# %%
r = evidence.hos_over_ps(df, boots, profiles)
best = r.loc[r.ratio.idxmax()]
print(f"Clause 1: Gaussian PS, largest γ² over S1–S5 and areas: {t[(t.field=='gaussian')&(t.summary=='ps')].gamma2.max():.3g} "
      f"(upper limit {t[(t.field=='gaussian')&(t.summary=='ps')].gamma2_hi.max():.3g}) against 130")
print(f"Clause 2: lognormal, γ²(HOS)/γ²(PS) over {len(r)} (summary, profile, area) cases: largest {best.ratio:.2f} "
      f"[{best.ratio_lo:.2f}, {best.ratio_hi:.2f}] ({best.summary}, {best.profile}, N = {best.N}); cases ≥ 10: {int((r.ratio >= 10).sum())}")
print("\nlognormal ratio γ²(summary)/γ²(PS), S1–S5, point estimates:")
print(r.pivot_table(index=["summary", "profile"], columns="N", values="ratio").round(2).to_string())

# %% [markdown]
# **Area dependence (the second falsifier).** max_N γ² / min_N γ² for the PS, for each profile. The Gaussian PS is the control: its analytic γ² already changes with N in this fixed-pixel geometry, because the lower cutoff 2k_f moves with the box (notebook 02), so the lognormal number must be read against the Gaussian one.

# %%
ad = pd.concat([evidence.area_dependence(df, boots, profiles, f, "ps") for f in ("gaussian", "lognormal")])
ad["ratio [95%]"] = ad.apply(lambda x: f"{x.ratio:.2f} [{x.ratio_lo:.2f}, {x.ratio_hi:.2f}]", axis=1)
print(ad.pivot(index="profile", columns="field", values="ratio [95%]").to_string())

# %% [markdown]
# ## Controls
#
# T1 (pure tilt) is absorbed: γ² ≈ 0 for every summary. O1 is orthogonal to the *power-spectrum* model by construction, so for the PS it has b ≈ 0 and a positive λ (γ² = λ/b² is a ratio of noise, not reported); for peaks and wavelet ℓ1 it is not orthogonal.

# %%
print("T1 γ² (max over cells):", df[df.profile == "T1"].gamma2.max())
print(df[df.profile == "O1"].pivot_table(index=["field", "summary"], columns="N", values="lam").round(4).to_string())
