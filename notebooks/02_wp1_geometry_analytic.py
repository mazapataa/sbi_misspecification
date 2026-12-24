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
# # 02. WP1 analytic geometry on the fixed-pixel grids
#
# Labels: **SOURCED**, **INFERRED**, **SPECULATIVE**. Everything here is computed inline (about 20 s). Nothing refers to the sealed held-out files.
#
# ## Geometry (decision C, CLAUDE.md §3a)
#
# - Pixel size Δ = 0.4, so k_Nyq = π/Δ ≈ 7.85. N ∈ {64, 128, 256, 512}, L = NΔ = 25.6 … 204.8.
# - Analysis range k ∈ [2k_f, 5] at every area, so every area sees the same k_max, below Nyquist.
# - The analytic reference is a **per-mode** sum over the half-plane lattice modes (θ†, F, b_lin, λ). Binned summaries, with bins merged until each holds ≥ 8 modes, are used only by the estimators.
# - γ² = λ / max_k b_k² (the pilot's definition; the 130 and 280 requirements refer to it), and γ²_M = λ / (Δθᵀ F Δθ) (Fisher norm, parameterization-invariant, ≤ γ²).

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from msbi import checks, discrepancy, evidence, geometry, plotting, spectra

plotting.set_style()
pd.set_option("display.width", 200)
root = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
req130, req280 = evidence.thresholds()
Ns = [64, 128, 256, 512]
names = ["S1", "S2", "S3", "S4", "S5", "T1", "O1", "A1"]
tab = geometry.lattice_table(Ns, names)
print("modes per area:", {N: int(spectra.lattice(N, N * spectra.PIXEL).mu.sum()) for N in Ns})

# %% [markdown]
# ## γ² and γ²_M against area
#
# **INFERRED.** Both λ and b² grow with the number of modes, so for a fixed set of modes γ² does not depend on area. In this fixed-pixel geometry the set of modes is *not* fixed: the lower cutoff 2k_f moves with the box (0.49 at N = 64, 0.061 at N = 512), which changes the lever arm in k that determines n.
# The tables below show the consequence: γ² varies with N, by up to a factor 3.4 for S3 and 1.5 for S5 between N = 64 and 512, and settles at large N (N = 256 to 512 changes S1 by 1%, S2 by 1%, S5 by 3%, S4 by 5%, S3 by 17%). The cell after the plot shows that the variation is the moving cutoff, not area as such.
# T1 (a pure tilt) is absorbed by the parameters, so γ² ≈ 0. O1 is orthogonal to the model by construction: its first-order bias is zero, so γ² = λ/b² is a ratio of a detectable λ to a second-order b and is not a meaningful number (see the λ table). A1 has b = 0 and λ = 0, so γ² is NaN.

# %%
for col in ["gamma2", "gamma2_M"]:
    print(col); print(tab.pivot(index="profile", columns="N", values=col).reindex(names).map(lambda x: f"{x:.4g}").to_string()); print()
print("requirements: γ² ≥", req130, "(β = 0.5) and", req280, "(β = 0.9)")

fig, ax = plt.subplots(figsize=(5.5, 3.3))
for n in ["S1", "S2", "S3", "S4", "S5"]:
    g = tab[tab.profile == n]
    ax.semilogy(g.N, g.gamma2, "o-", color=plotting.PROFILE_COLORS[n], label=n)
ax.axhline(req130, color="k", ls="--", lw=1); ax.set_xscale("log", base=2); ax.set_xlabel("N"); ax.set_ylabel("γ² (per-mode analytic)"); ax.set_ylim(1e-3, 1e3); ax.legend(ncol=3)
plt.show()

# %% [markdown]
# **The cause is the moving cutoff (INFERRED, computed).** The same analytic geometry over a *common* range k ∈ [0.491, 5] (the 2k_f of the N = 64 box) at every area gives a γ² that is nearly independent of N; compare with the table above:

# %%
common = geometry.lattice_table(Ns, ["S1", "S2", "S3", "S4", "S5"], kmin=2 * 2 * np.pi / (64 * spectra.PIXEL))
print("γ² over a common k range [0.491, 5]"); print(common.pivot(index="profile", columns="N", values="gamma2").round(4).to_string())

# %% [markdown]
# For a fixed profile, b grows as √(number of modes) ∝ L and λ as the number of modes ∝ L². The rows below show λ/L² and b_n/L, which become constant only when the cutoff is far below the scales of the profile (S1 and S5 at large N):

# %%
sc = tab[tab.profile.isin(["S1", "S4", "S5"])].assign(**{"λ/L²": lambda d: d.lam / d.L**2, "b_n/L": lambda d: d.b_n / d.L})
print(sc.pivot(index="profile", columns="N", values="λ/L²").round(5).to_string()); print()
print(sc.pivot(index="profile", columns="N", values="b_n/L").round(5).to_string())

# %% [markdown]
# **O1 control (detectable by construction).** λ is positive and grows as L² while b_lin is zero to machine precision:

# %%
o1 = tab[tab.profile == "O1"].set_index("N")
print(pd.DataFrame({"λ": o1.lam, "λ/L²": o1.lam / o1.L**2, "|b_lin|": o1[["blin_lnA", "blin_n"]].abs().max(axis=1)}).to_string())

# %% [markdown]
# ## The scale-cut rule and the oracle cut (the pilot's study, on the lattice geometry)
#
# For each profile and area: the oracle k_max (the largest scale cut with |b| ≤ 0.3σ at every smaller cut), the k_max chosen by the goodness-of-fit rule (one cut below the first rejection of the χ²(j − 2) test at 5%), and the probability that the selected cut still has |b| > 0.3σ. R = 400 realizations per case, drawn exactly from the lattice model. The pilot found P(bias > 0.3σ) between 82% and 90% for the baryon-like profiles.

# %%
def profile_dict(N):
    modes = spectra.lattice(N, N * spectra.PIXEL).modes()
    return {n: (discrepancy.make_o1(N * spectra.PIXEL, 5.0, "S5", 1.0, bins=modes) if n == "O1" else discrepancy.get(n)) for n in names}

cut = pd.concat([checks.scale_cut_study(spectra.lattice(N, N * spectra.PIXEL).bins(), profile_dict(N), R=400, seed=1).assign(N=N) for N in Ns])
print(cut.pivot(index="profile", columns="N", values="P_bias_gt_0p3").reindex(names).round(3).to_string()); print("\nk_max oracle")
print(cut.pivot(index="profile", columns="N", values="kmax_oracle").reindex(names).round(2).to_string()); print("\nk_max chosen by the rule (median)")
print(cut.pivot(index="profile", columns="N", values="kmax_rule_med").reindex(names).round(2).to_string())

# %% [markdown]
# ## A1: the null rejection rate of the goodness-of-fit rule (decision F)
#
# **Superseded on 24 Dec 2026:** the χ²(j − 2) reference shown here was replaced by a Monte Carlo null (notebook 03, "Monte Carlo GoF null"). This section is kept as the record of why.
#
# Under A1 the per-test rejection rate must lie within 0.05 ± 3 binomial standard errors at each area. With R = 2,000 the band is ±0.0146 (`tests/test_checks.py`; the N = 512 case is a strict xfail, see below). Each point is one scale cut j = 3 … B.

# %%
R = 2000
se = np.sqrt(0.05 * 0.95 / R)
big = pd.read_csv(root / "results" / "summary" / "a1_rejection.csv")
fig, axs = plt.subplots(1, 4, figsize=(12, 2.8), sharey=True)
for ax, N in zip(axs, Ns):
    gb = spectra.lattice(N, N * spectra.PIXEL).bins()
    r = checks.gof_rejection_rates(gb, None, R, np.random.default_rng(100 + N))
    j = np.arange(3, gb.B + 1)
    ax.axhspan(0.05 - 3 * se, 0.05 + 3 * se, color="0.9"); ax.plot(j, r, "o-", ms=3, label=f"R = {R}")
    b = big[big.N == N]; ax.plot(b.j, b.rate, "s-", ms=3, color="C3", label=f"R = {int(b.R.iloc[0])}")
    ax.axhline(0.05, color="k", lw=0.8); ax.set_title(f"N = {N}"); ax.set_xlabel("scale cut j")
    print(f"N = {N}: R = {R} rates in [{r.min():.4f}, {r.max():.4f}]; outside the band: {list(j[np.abs(r - 0.05) > 3 * se])}")
axs[0].set_ylabel("rejection rate under A1"); axs[0].legend(); plt.tight_layout(); plt.show()

# %% [markdown]
# **Finding (INFERRED from the 16,000-draw run in `results/summary/a1_rejection.csv`).** At N = 512 one cut (j = 15) rejects at 0.0695, just outside the band, and with R = 16,000 the rate drifts from 0.046 at j = 3 to 0.061 at j = 19 (+6.5 standard errors); at N = 64 the cut j = 5 is at 0.042 (−4.9 s.e.).
# So the χ²(j − 2) calibration of the rule is slightly off for merged bins of 8–50 modes (the binned estimates are skewed and heavy-tailed), by roughly −0.008 to +0.011. The data are drawn exactly and the model is the exact lattice mean, so this is a property of the χ² approximation, not of the simulation.
