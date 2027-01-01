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
# # 10. M7: remedies (widen, template correction, trust mixture), dev and held-out
#
# Labels: **SOURCED**, **INFERRED**, **SPECULATIVE**. This notebook **only loads** committed summary tables in `results/summary/` and runs no simulation. The formulas are in report section 3.5 (T21–T24).
#
# **Design (SOURCED, CLAUDE.md §3k).** M7 compares remedies and does not route between them.
# - **Classes:** A1 (no discrepancy), D1 (absorbed discrepancy: S1–S4 and T1 at five amplitudes), O1 (the harmless orthogonal control) and D2 (truth outside the training box).
# - **Remedies:**
#   - *none*: the 3-seed `wp2npe2` ensemble;
#   - *widen*: NPEs retrained on the 3× box;
#   - *template-corrected*: $q(\theta\mid s - \hat\Delta_K(\theta_{\rm ref}))$ with a paired template, K ∈ {1, 5}, θ_ref = the posterior mean (primary) or the true θ (secondary);
#   - *trust mixture* (addendum): $p\,q_c + (1-p)\,q$.
#
# **Status of each part.**
# - Part A (dev) verdicts are dev values.
# - The Part B rows (held-out, opened 29 Dec 2026) are **confirmatory and final**.
# - Everything computed after opening is **EXPLORATORY**: the oracle table h and the 30 Dec copy-weighting recomputation.

# %%
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from pathlib import Path
from msbi import plotting
plotting.set_style()
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40); pd.set_option("display.max_colwidth", 120)
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
S = ROOT / "results" / "summary"
rd = lambda n, **k: pd.read_csv(S / n, **k)

# %% [markdown]
# ## 1. Part A (dev): class × remedy table, pooled over the 8 cells
# `err` is the mean over (ln A, n) of |posterior mean − θ_true| / σ, where σ is the unchanged posterior's s.d. `cov68/95_minus_nominal` is HPD coverage minus the nominal level. Intervals are 95% case bootstraps (B = 2000). Source: `results/summary/m7_dev_class_tables.csv`.

# %%
ct = rd("m7_dev_class_tables.csv")
pool = ct[ct.cell == "pooled"]
print(pool[["cls", "variant", "n_obs", "err", "err_lo", "err_hi", "cov68_minus_nominal", "cov95_minus_nominal"]].round(3).to_string(index=False))

# %% [markdown]
# **Noise floor (derived in report 3.A.7).** For a calibrated posterior the expected error is $\sqrt{2/\pi}$. The matched-A1 `none` error per cell is compared with that value below. Source: `m7_dev_noise_floor.csv`.

# %%
nf = rd("m7_dev_noise_floor.csv")
print(nf.round(4).to_string(index=False)); print(f"sqrt(2/pi) = {np.sqrt(2/np.pi):.4f}")

# %% [markdown]
# **Bias removal and break-even trust (dev).**
# - The residual bias norm after correction (K = 5, θ_ref = posterior mean) is compared with the matched-A1 floor (`m7_dev_44_residual.csv`).
# - p* = harm/(harm + gain) is shown per group, the registered population (`m7_dev_44_pstar_groups.csv`).
# - Widen on the D2 truths is in `m7_dev_d2_per_truth.csv`.

# %%
print(rd("m7_dev_44_residual.csv").round(4).to_string(index=False))
k5 = rd("m7_dev_44_pstar_groups.csv")          # the registered population: cell x profile x m groups with gain >= 0.3 sigma, K = 5
print(f"\np* (K = 5, groups with gain >= 0.3 sigma): n = {len(k5)}, median {k5.pstar.median():.3f}, range [{k5.pstar.min():.3f}, {k5.pstar.max():.3f}], "
      f"inside [0.4, 0.6]: {int(k5.pstar.between(0.4, 0.6).sum())}")
d2 = rd("m7_dev_d2_per_truth.csv", header=[0, 1], index_col=[0, 1, 2])
print(f"D2 truth x cell cases: {len(d2)}; widen lowers the error in {int((d2[('err','widen')] < d2[('err','none')]).sum())}; "
      f"mean error none {d2[('err','none')].mean():.2f} -> widen {d2[('err','widen')].mean():.2f} (sigma)")

# %% [markdown]
# **Reading (INFERRED).**
# - On dev the template correction brings D1 down to the noise floor of a calibrated posterior mean. The registered ratio P1 failed because that floor is irreducible (CLAUDE.md §3k erratum).
# - p* sits near 0.5 because harm on A1 mirrors gain on D1 (report 3.A.9).
# - Widen helps only D2.

# %% [markdown]
# ## 2. Trust-mixture addendum (dev; pre-registered 29 Dec 2026)
# Sources: `m7_mix_M1_pooled.csv` (expected loss under trust p; cluster 95% interval), `m7_mix_M2_check.csv` (coverage at evaluation mix = p), `m7_mix_M3_strata.csv` (by group bias norm), `m7_mix_M4_grid.csv` (evaluation mix π × p).

# %%
print(rd("m7_mix_M1_pooled.csv").round(4).to_string(index=False)); print()
print(rd("m7_mix_M2_check.csv").round(4).to_string(index=False)); print()
m3 = rd("m7_mix_M3_strata.csv")
print(m3.pivot(index="bias_stratum", columns="p", values="diff_mix_minus_best_pure").round(4))

# %%
g = rd("m7_mix_M4_grid.csv")
fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
for i, p in enumerate(sorted(g.p.unique())):
    q = g[g.p == p].sort_values("pi")
    axs[0].errorbar(q.pi, q.loss_mix, yerr=[q.loss_mix - q.loss_mix_lo, q.loss_mix_hi - q.loss_mix], fmt="o-", color=f"C{i}", ms=3, capsize=2, label=f"mixture p = {p}")
    axs[1].errorbar(q.pi, q.c68_mix, yerr=[q.c68_mix - q.c68_mix_lo, q.c68_mix_hi - q.c68_mix], fmt="o-", color=f"C{i}", ms=3, capsize=2, label=f"p = {p}")
q = g[g.p == g.p.min()].sort_values("pi")
axs[0].plot(q.pi, q.loss_none, "k--", lw=1, label="none"); axs[0].plot(q.pi, q.loss_corr, "k:", lw=1, label="corrected")
axs[1].axhspan(-0.03, 0.03, color="0.9", zorder=0); axs[1].axhline(0, color="k", lw=0.6)
axs[0].set_xlabel("evaluation mix pi (share of D1)"); axs[0].set_ylabel("mean error (sigma)"); axs[0].legend(fontsize=7)
axs[1].set_xlabel("evaluation mix pi (share of D1)"); axs[1].set_ylabel("HPD68 coverage - 0.68"); axs[1].legend(fontsize=7)
plt.tight_layout(); plt.show()

# %% [markdown]
# **Reading.**
# - SOURCED (CLAUDE.md §3k addendum): M1 and M2 were met.
# - INFERRED, derived in report 3.A.9: the p = 0.5 curves are flat in π in both loss and coverage, which is the mirror symmetry of harm and gain.
# - p = 0.25 and p = 0.75 lose coverage when π is far from p.

# %% [markdown]
# ## 3. Part B (held-out, confirmatory, final): the verdict table
# The table is verbatim from `m7_partB_verdicts_dev_heldout.csv`. The held-out verdicts are final.

# %%
vb = rd("m7_partB_verdicts_dev_heldout.csv")
print(vb[["row", "dev_verdict", "heldout_verdict", "heldout_sampling_failures"]].to_string(index=False))
for _, r in vb[vb.row.str.startswith("Remedy")].iterrows():
    print(f"\n{r.row}\n  dev:      {r.dev_value}\n  held-out: {r.heldout_value}")

# %% [markdown]
# ## 4. The oracle check, table h (EXPLORATORY, post hoc)
# The residual is shown with θ_ref = the posterior mean ("post", the registered remedy) and with θ_ref = the true θ ("true", the oracle, a diagnosis), per held-out profile and stratum of uncorrected bias. Source: `m7_partB_diag_h_oracle_ref.csv`. Report figure F5.

# %%
h = rd("m7_partB_diag_h_oracle_ref.csv")
print(h[["profile", "stratum", "n", "residual_post", "residual_true", "true_minus_post", "floor"]].round(3).to_string(index=False))

# %% [markdown]
# ![F5](../report/figures/F5_m7_oracle_residual.png)
#
# **Reading (INFERRED, post hoc; CLAUDE.md §3k diagnostics h).**
# - The oracle removes most of the excess residual of the two pixel families.
# - In the k-space profiles, post ≈ true.
# - The hypothesis recorded then: the template is built at the wrong θ for operators whose summary-space effect depends on θ. M7b (notebook 11) tested it.

# %% [markdown]
# ## 5. The 30 Dec copy-weighting deviation: as registered vs collapsed (EXPLORATORY)
# In the remedy rows, the two amplitude-free pixel families were counted once per amplitude: 5 copies of the same observations, each with an independent template.
# - The recorded verdicts **stand as registered**.
# - The collapsed recomputation (m = 1.0 only) is EXPLORATORY.
#
# Source: `m7b_s4_0_collapsed.csv` (`scripts/diagnostics/m7b_s4_collapse_copies.py`).

# %%
c = rd("m7b_s4_0_collapsed.csv")
v = c[c.variant.isin(["as registered (copies per amplitude)", "collapsed: m = 1.0 only"])]
rows = []
for var, q in v.groupby("variant", sort=False):
    r = q.set_index("table")
    rows.append(dict(variant=var,
                     residual=r.loc["v_resid", "residual_post"], residual_n=int(r.loc["v_resid", "n_groups"]), floor_plus_005=r.loc["v_resid", "floor"] + 0.05,
                     residual_rule_pass=r.loc["v_resid", "rule_pass_post"],
                     pstar_inside=r.loc["pstar", "pstar_inside"], pstar_groups=int(r.loc["pstar", "n_groups"]), pstar_rule_pass=r.loc["pstar", "rule_pass"],
                     mix_max_abs_cov_err=r.loc["mix50", "mix_max_abs_cov_err"], mix_rule_pass=r.loc["mix50", "rule_pass"]))
print(pd.DataFrame(rows).round(4).T.to_string(header=False))

# %% [markdown]
# **Reading (SOURCED: CLAUDE.md §3k, deviation of 30 Dec 2026).**
# - With the copies collapsed, the residual and p* rows still fail their rules.
# - The mixture row would pass (max |coverage error| within 0.03).
# - The recorded verdicts are not re-scored: residual FAIL, harm/gain FAIL, mixture FAIL.
