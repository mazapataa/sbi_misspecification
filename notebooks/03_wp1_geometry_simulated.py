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

# %% [markdown]
# ---
# # M2 close-out (decisions of 24 Dec 2026)
#
# ## H1 status (recorded verbatim in CLAUDE.md §3b)
#
# - Clause 1 (Gaussian PS γ² < 130 at every area): met. Maximum 1.0.
# - Tenfold clause for fixed higher-order summaries: falsified. Maximum ratio 3.29 [2.76, 3.88]; 0 of 40 cases ≥ 10. The learned summary is pending in M5.
# - Area falsifier as originally written: fired, but confounded. The analysis range moved with the box (2k_f from 0.49 to 0.061), and the lognormal non-Gaussianity changed with area (pixel variance from 0.89 to 1.63).
#
# ## M2c: the controlled area scan
#
# **Pre-registered before it was run.** Every Gaussian and lognormal field is generated with P(k) = 0 for k < 0.49, and the analysis range is k ∈ [0.49, 5] at every N ∈ {64, 128, 256, 512}, so every area has the same k content and only the number of modes changes. Peak thresholds are quantiles of the fiducial peak-height distribution (fixed once per field type and N), so no bin empties. **Corrected falsifier:** H1's area clause fails if the lognormal-PS γ² of any of S1–S5 varies by more than a factor of 2 across N in this scan.

# %%
dfc, bootsc, _ = evidence.load_wp1(root / "results", "wp1c")
Pcut = lambda k: np.where(k >= 0.49 * (1 - 1e-9), k**-2.0, 0.0)
vc = {N: fields.lognormal_variance(Pcut, fields.Grid(N, N * spectra.PIXEL)) for N in (64, 128, 256, 512)}
print("lognormal pixel variance with the cut:", {N: round(v, 3) for N, v in vc.items()}, "(without it: 0.886 at N = 64 to 1.626 at N = 512)")
print("d_eff of the peaks summary in the controlled scan:", sorted(set(dfc[dfc.summary == "peaks"].d_eff)), "(no bin empties)")
for field in ("lognormal", "gaussian"):
    ct = evidence.corrected_area_falsifier(dfc, bootsc, profiles, field=field)
    ct["max_N / min_N [95%]"] = ct.apply(lambda x: f"{x.ratio:.2f} [{x.ratio_lo:.2f}, {x.ratio_hi:.2f}]", axis=1)
    print(f"\n{field} PS, γ² across N in the controlled scan:"); print(ct[["profile", "max_N / min_N [95%]", "argmax_N", "argmin_N", "fails"]].to_string(index=False))
    if field == "lognormal":
        print("\n=> corrected area falsifier fires for", int(ct.fails.sum()), "of 5 profiles (criterion: ratio > 2)")

# %%
fig = plotting.plot_gamma2_grid(dfc, req130, req280, col="gamma2"); plt.show()
print("largest upper interval limit over all S1–S5 cells of the controlled scan:", round(dfc[dfc.profile.isin(['S1','S2','S3','S4','S5'])].gamma2_hi.max(), 3))

# %% [markdown]
# ### Area decomposition (SPECULATIVE interpretation)
#
# The ratio γ²(physical scan) / γ²(controlled scan) at each N (the physical scan re-run with the same quantile peak binning, so the peaks summary is compared like with like; the PS and wavelet results are identical to the original run). **INFERRED:** it separates pure mode counting (the controlled scan) from the effect of the box on the analysis range and, for lognormal fields, of large-scale power on small-scale statistics through mode coupling.
# **SPECULATIVE:** this decomposition may be a toy mechanism for the faster-than-√area bias growth reported by Tersenov et al. 2026 (arXiv:2609.09131). Nothing beyond the toy is claimed.

# %%
dfq, bootsq, _ = evidence.load_wp1(root / "results", "wp1pq")
dec = evidence.area_decomposition(dfq, bootsq, dfc, bootsc, profiles)
for field in ("lognormal", "gaussian"):
    for summ in ("ps", "l1", "peaks"):
        g = dec[(dec.field == field) & (dec.summary == summ)]
        v = g.assign(v=g.apply(lambda r: f"{r.ratio:.2f} [{r.ratio_lo:.2f}, {r.ratio_hi:.2f}]", axis=1)).pivot(index="profile", columns="N", values="v")
        print(f"{field}, {summ}: γ²(physical) / γ²(controlled)"); print(v.to_string()); print()
fig, axs = plt.subplots(1, 2, figsize=(10, 3.3), sharey=True)
for ax, field in zip(axs, ("gaussian", "lognormal")):
    for p in ["S1", "S2", "S3", "S4", "S5"]:
        g = dec[(dec.field == field) & (dec.summary == "ps") & (dec.profile == p)].sort_values("N")
        ax.plot(g.N, g.ratio, "o-", color=plotting.PROFILE_COLORS[p], label=p); ax.fill_between(g.N, g.ratio_lo, g.ratio_hi, color=plotting.PROFILE_COLORS[p], alpha=0.2, lw=0)
    ax.axhline(1, color="k", lw=0.8); ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_title(f"{field}, PS"); ax.set_xlabel("N")
axs[0].set_ylabel("γ²(physical) / γ²(controlled)"); axs[0].legend(ncol=3); plt.tight_layout(); plt.show()

# %% [markdown]
# **Reading the decomposition (INFERRED, computed).** At N = 64 the two scans analyse the same modes, so the Gaussian-PS ratio is exactly 1. For the Gaussian field the ratio grows only through the moving analysis range (the cutoff 2k_f). For the lognormal field it grows further. Dividing the lognormal ratio by the Gaussian one removes the cutoff effect and leaves the part that depends on the field's non-Gaussianity, i.e. the large-scale power coupling into small-scale statistics (SPECULATIVE as a mechanism). The peaks ratios are not interpretable: the controlled-scan peaks γ² is 10⁻³–10⁻², where the estimator is noise-dominated.

# %%
for summ in ("ps", "l1"):
    r = dec[dec.summary == summ].pivot_table(index=["profile", "N"], columns="field", values="ratio")
    print(f"{summ}: (lognormal ratio) / (Gaussian ratio), the non-Gaussian share of the area dependence")
    print((r.lognormal / r.gaussian).unstack("N").round(2).to_string()); print()

# %% [markdown]
# ## Monte Carlo GoF null (replacing χ²(j − 2))
#
# For every (field type, N, scale cut j): 20,000 replicates of the goodness-of-fit statistic under A1 with the same Whittle fit as the analysis, giving the critical value; the A1 rejection rate is then measured on 2,000 independent replicates (different seeds). The record of why this was needed, the χ² rates with R = 16,000, is `results/summary/a1_rejection.csv` (N = 512: 0.046 at j = 3 rising to 0.061 at j = 19; N = 64, j = 5: −4.9 s.e.).

# %%
mcA1 = pd.read_csv(root / "results" / "summary" / "a1_rejection_mc.csv")
prim = mcA1[mcA1.test_tag == 3]
s = prim.groupby(["experiment", "field", "N"]).agg(cuts=("j", "size"), rate_min=("rate", "min"), rate_max=("rate", "max"), mean_z=("z_vs_0p05", "mean"),
                                                    max_abs_z=("z_vs_0p05", lambda z: z.abs().max()))
s["crit_mc/chi2 range"] = prim.assign(r=prim.crit_mc / prim.crit_chi2).groupby(["experiment", "field", "N"]).r.agg(lambda r: f"{r.min():.2f}–{r.max():.2f}")
print(s.round(3).to_string())
print(f"\nprimary check: {len(prim)} (cell, cut) rows in 16 cells; overall mean rate {prim.rate.mean():.4f}, mean z {prim.z_vs_0p05.mean():+.2f}; "
      f"rows beyond 3 s.e.: {int((prim.z_vs_0p05.abs() > 3).sum())} in cells {s[s.max_abs_z > 3].index.tolist()}")

# %% [markdown]
# **Status of the criterion (within ±3 s.e. of 0.05 at every N and j, independent seeds).** On the primary draw (2,000 test replicates) it is met in 14 of 16 cells and not met in two, by 3 of 254 rows with opposite signs and no overall offset: Gaussian N = 512 (physical scan) at j = 14, and lognormal N = 256 (controlled scan) at j = 16–17. Both were replicated on fresh independent draws:

# %%
for tag, lab in ((4, "2,000 fresh draws"), (5, "20,000 fresh draws")):
    r = mcA1[mcA1.test_tag == tag]
    t = r.groupby(["experiment", "field", "N"]).agg(rate_min=("rate", "min"), rate_max=("rate", "max"), mean_rate=("rate", "mean"),
                                                     max_abs_z=("z_vs_0p05", lambda z: z.abs().max()), max_abs_z_incl_null_error=("z_incl_null_error", lambda z: z.abs().max()))
    print(lab); print(t.round(4).to_string()); print()

# %% [markdown]
# The 2,000-draw replications are within 3 s.e. (max |z| 1.54 and 0.92). With 20,000 fresh draws Gaussian N = 512 is within 3 s.e.; lognormal N = 256 (controlled) shows a small residual over-rejection (mean rate 0.053, z = 3.8 against the test s.e. alone and 2.7 once the 1.5×10⁻³ error of a critical value estimated from 20,000 null replicates is included). That is the resolution limit of a 20,000-replicate null (INFERRED); a null with about 10⁵ replicates would remove it.

# %% [markdown]
# ## The DP1 table recomputed with the Monte Carlo λ_β
#
# For each cell the profile with the largest γ² (from the original table), the Monte Carlo noncentrality for power 0.5 and 0.9 along that profile's Δ⊥, and the requirement λ_β/b_tol². The 130/280 are the χ²(18) values; a summary with d_eff numbers has d_eff − 2 degrees of freedom, so ℓ1 (4 numbers) needs less and a 17-bin PS about the same. The last column is the upper 95% limit of γ² as a fraction of the Monte Carlo requirement for power 0.5.

# %%
for exp, label in (("wp1", "physical scan (the DP1 table)"), ("wp1c", "controlled scan")):
    mc = pd.read_csv(root / "results" / "summary" / f"{exp}_dp1_mc.csv")
    print(label)
    print(mc[["field", "summary", "N", "profile", "d_eff", "gamma2", "gamma2_hi", "req130_chi2", "req130_mc", "req280_chi2", "req280_mc", "hi_over_req130_mc"]].round(3).to_string(index=False))
    print(f"=> cells with γ² upper limit ≥ the Monte Carlo requirement for power 0.5: {int((mc.hi_over_req130_mc >= 1).sum())} of {len(mc)}; "
          f"largest ratio {mc.hi_over_req130_mc.max():.3f} (the requirement is ≥ {mc.req130_mc.min():.0f})\n")

# %% [markdown]
# ## Which component drives the area dependence: the bias or λ? (correction of 25 Dec 2026)
#
# γ² = λ/b² = (λ/n)/(b²/n) can rise with N because λ rises faster than the number of modes n, or because the bias b falls relative to √n. A link to *faster-than-√area bias growth* must therefore come from the bias itself, not from γ². Below, for the physical and the controlled scans and both field types: b = max_k |b_k| (σ units), b/√n_modes and λ/n_modes normalized to N = 64, the γ² ratio (identically (λ/n ratio)/(b/√n ratio)²), and the driver of the γ² change. n_modes is the number of independent modes of the analysis range (lattice counts); simulated first-order geometry from the WP1 runs.

# %%
nm_phys = {N: spectra.lattice(N, N * spectra.PIXEL).mu.sum() for N in (64, 128, 256, 512)}
nm_ctrl = {N: spectra.lattice(N, N * spectra.PIXEL, kmin=0.49).mu.sum() for N in (64, 128, 256, 512)}
sc = pd.concat([evidence.area_scaling_table(df, nm_phys).assign(scan="physical"), evidence.area_scaling_table(dfc, nm_ctrl).assign(scan="controlled")])
for summ in ("ps", "l1"):
    t = sc[(sc.summary == summ) & (sc.N == 512)].pivot_table(index=["field", "profile"], columns="scan", values=["b_over_sqrtn", "lam_over_n", "gamma2_ratio"])
    d = sc[(sc.summary == summ) & (sc.N == 512)].pivot_table(index=["field", "profile"], columns="scan", values="driver", aggfunc="first")
    out = t.round(2).copy(); out[("driver", "physical")] = d["physical"]; out[("driver", "controlled")] = d["controlled"]
    print(f"{summ}, N = 512 relative to N = 64"); print(out.to_string()); print()

# %% [markdown]
# **Reading (INFERRED, computed).** The statement below is made by the code from the numbers above, with the criteria fixed here: the physical b/√n "rises" if its median over S1–S5 at N = 512 is ≥ 1.25 and the controlled one is "flat" if it lies within 0.85–1.15.

# %%
for field in ("lognormal", "gaussian"):
    for summ in ("ps", "l1"):
        g = sc[(sc.field == field) & (sc.summary == summ) & (sc.N == 512)]
        mp, mc = g[g.scan == "physical"].b_over_sqrtn.median(), g[g.scan == "controlled"].b_over_sqrtn.median()
        ok = mp >= 1.25 and 0.85 <= mc <= 1.15
        print(f"{field:9s} {summ:3s}: median b/√n at N = 512 (rel. to 64): physical {mp:.2f}, controlled {mc:.2f} -> "
              f"{'super-√A pattern present (toy mechanism may be stated, SPECULATIVE)' if ok else 'pattern NOT present: no super-√A claim'}")

# %% [markdown]
# ## Direct power check at the bias tolerance (decision of 25 Dec 2026)
#
# Which statistic is calibrated by what (CLAUDE.md §3c): the A1/GoF **rule** is the diagonal Pearson statistic Σ n_b(P̂_b/μ_b(θ̂) − 1)² on the binned PS with a Whittle fit (Monte Carlo null per scale cut); the **λ_β table** above calibrates the linearised **Mahalanobis** χ² with the simulated C, for each summary. They are different tests, so the λ → power mapping behind the 52–377 requirements is not exactly the rule we run, and this direct check is reported next to the λ-based table.
# For each S1–S5 profile, field type and N the amplitude is scaled so that the exact (per-mode lattice, pseudo-true) max_k |b_k| = 0.3, 2,000 maps are simulated, and the rejection rate of each Monte Carlo-calibrated test is recorded. If the tolerance is undetectable the rates are close to α = 0.05 (s.e. of a rate 0.0049).

# %%
pw = pd.read_csv(root / "results" / "summary" / "wp1_power_at_tolerance.csv")
cols = ["power_rule_ps", "power_mahal_ps", "power_mahal_peaks", "power_mahal_l1"]
print(pw.groupby(["field", "N"])[cols].agg(["min", "max"]).round(3).to_string())
print(f"\nall {len(pw)} cells: " + "; ".join(f"{c.replace('power_', '')} {pw[c].min():.3f}–{pw[c].max():.3f} (mean {pw[c].mean():.3f})" for c in cols))
print("cells above 0.10 (power clearly above alpha):", int((pw[cols] > 0.10).any(axis=1).sum()), "of", len(pw))
