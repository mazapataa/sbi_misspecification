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
# # 11. M7b: θ-dependence of the template (D, the iterated template, the held-out record)
#
# Labels: **SOURCED**, **INFERRED**, **SPECULATIVE**. This notebook **only loads** committed tables in `results/summary/m7b_*.csv` and runs no simulation. The formulas are in report section 3.6 (T25–T27).
#
# **Question (SOURCED, CLAUDE.md §3l–§3m).** The M7 oracle check suggested that the template-corrected posterior fails when the summary-space effect of a discrepancy depends on θ and the template is built at the wrong θ_ref.
# - **Measure** of that dependence: the template sensitivity $D = \|(\Pi\,\partial\Delta/\partial\theta_k)\,\sigma_k/\sigma_j\|_2$.
# - **Remedy:** iterate θ_ref.
# - **Registered claims:** C1–C6 (30 Dec 2026), evaluated on a sealed set of four new operators (HKt and HKm in k-space; HPb and HPm in pixel space).
#
# **Status of each part.**
# - Stages 1–3 are dev, except where they touch the opened M7 held-out family; those parts are EXPLORATORY.
# - The M7b claims are **confirmatory and final**.
# - The diagnostics of 31 Dec are **EXPLORATORY**.

# %%
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from pathlib import Path
from scipy import stats
from msbi import plotting
plotting.set_style()
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40); pd.set_option("display.max_colwidth", 100)
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
S = ROOT / "results" / "summary"
rd = lambda n, **k: pd.read_csv(S / n, **k)

# %% [markdown]
# ## 1. D for every profile
# D is measured at θ0 = (0, 2) with K = 100 paired runs and a step of 1σ, with 90% bootstrap intervals.
# - (a) The M7 dev profiles (dev) and the opened M7 held-out profiles (EXPLORATORY): `m7b_b_D.csv`.
# - (b) The stage-2 dev candidates Kb, Ks, Pc and Pt (dev): `m7b_s2b_D_dev.csv`.
# - (c) The sealed M7b operators, with D_max over the five θ0 (confirmatory phase 1, committed before any residual was computed): `m7b_heldout_phase1.csv`.

# %%
d1 = rd("m7b_b_D.csv"); d2 = rd("m7b_s2b_D_dev.csv"); d3 = rd("m7b_heldout_phase1.csv")
t1 = d1.groupby(["set", "profile", "summary"]).D.agg(["min", "max"])
t2 = d2.groupby(["profile", "summary"]).D_theta0.agg(["min", "max"])
t3 = d3.groupby(["operator", "summary"]).D_max.agg(["min", "max"])
print("(a) M7 profiles, D at theta0 (range over field x N):\n", t1.round(4), "\n")
print("(b) stage-2 dev candidates, D at theta0 (range over strength x field x N):\n", t2.round(4), "\n")
print("(c) sealed M7b operators, D_max (range over strength x field x N):\n", t3.round(4))

# %%
fig, ax = plt.subplots(figsize=(10, 3.8))
lab, vals, cols = [], [], []
for (st, p, s), g in d1.groupby(["set", "profile", "summary"]):
    lab.append(f"{p}\n{s}"); vals.append(g.D.clip(lower=1e-6).values); cols.append("C0" if st == "dev" else "C1")
for (p, s), g in d2.groupby(["profile", "summary"]):
    lab.append(f"{p}\n{s}"); vals.append(g.D_theta0.clip(lower=1e-6).values); cols.append("C2")
for (p, s), g in d3.groupby(["operator", "summary"]):
    lab.append(f"{p}\n{s}"); vals.append(g.D_max.clip(lower=1e-6).values); cols.append("C3")
for i, (v, c) in enumerate(zip(vals, cols)):
    ax.scatter(np.full(len(v), i) + np.random.default_rng(i).uniform(-0.2, 0.2, len(v)), v, s=8, color=c)
ax.axhline(0.03, color="k", ls=":", lw=1); ax.axhline(0.1, color="k", ls="--", lw=1)
ax.set_yscale("log"); ax.set_xticks(range(len(lab))); ax.set_xticklabels(lab, fontsize=6); ax.set_ylabel("D (clipped at 1e-6)")
for c, t in (("C0", "M7 dev"), ("C1", "M7 held-out (EXPLORATORY)"), ("C2", "stage-2 dev"), ("C3", "M7b sealed, D_max")):
    ax.scatter([], [], color=c, s=10, label=t)
ax.legend(fontsize=7, ncol=4, loc="upper left"); ax.set_title("template sensitivity D; dotted 0.03 (low), dashed 0.1 (high)")
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 2. D × bias against the oracle gap (stage 1; EXPLORATORY, opened M7 held-out family)
# Source: `m7b_b_check_D_vs_gap.csv`. One point per held-out profile × summary × field. Report figure F6, left panel.

# %%
g = rd("m7b_b_check_D_vs_gap.csv")
r1, p1 = stats.spearmanr(g.D_x_bias, g.post_minus_true); r0, p0 = stats.spearmanr(g.D_meanN, g.post_minus_true)
print(f"Spearman(D x bias, post - true) = {r1:.2f} (p = {p1:.1g}); Spearman(D, post - true) = {r0:.2f} (p = {p0:.1g}); n = {len(g)}")
print(g[["profile", "summary", "field", "n", "D_meanN", "median_uncorrected_bias", "D_x_bias", "post_minus_true"]].round(4).to_string(index=False))

# %% [markdown]
# ## 3. Contraction of the iterated template (stage 2, dev)
# After t corrections the reference error is predicted to fall as $D^t\,b$ (derived in report 3.A.10). Source: `m7b_s2c_iter_dev.csv`, table = contraction. Report figure F6, right panel. The residual table by D class:

# %%
c2 = rd("m7b_s2c_iter_dev.csv")
r = c2[(c2.table == "residual") & (c2.profile == "all")]
print(r[["cls_D", "stratum", "n_groups", "residual_onestep", "residual_iter", "residual_oracle", "cell_floor"]].round(3).to_string(index=False))

# %% [markdown]
# ![F6](../report/figures/F6_m7b_mechanism.png)
#
# **Stage 3b (dev; `m7b_s3b_pt_T20.csv`).** For Pt, 20 corrections did worse than 5. The linear contraction holds only for the first few corrections (INFERRED, CLAUDE.md §3l).

# %%
pt = rd("m7b_s3b_pt_T20.csv")
allrow, pt = pt[pt.cell == "all"].iloc[0], pt[pt.cell != "all"]
print(f"Pt pooled ({int(allrow.n_groups)} groups): residual iter(5) {allrow.residual_iter5:.3f}, iter(20) {allrow.residual_iter20:.3f}, oracle {allrow.residual_oracle:.3f}, floor {allrow.cell_floor:.3f}")
print(f"cells: {len(pt)}; meeting floor + 0.05 at t = 20: {int(pt.iter20_le_floor_plus_005.sum())}; with D_max^20 x bias <= 0.1: {int(pt.P20_le_01.sum())}")
print(pt[["cell", "strength", "n_groups", "D_max", "residual_iter5", "residual_iter20", "residual_oracle", "cell_floor", "iter20_le_floor_plus_005"]].round(3).to_string(index=False))

# %% [markdown]
# *The pooled row (`cell = all`) is the population value quoted in CLAUDE.md §3l stage 3b.*

# %% [markdown]
# ## 4. The 2x2 design: domain × D class (confirmatory phase 1)
# Units are operator × strength × summary × field × N. A unit enters a claim only if it has population groups, which gives it a P. Source: `m7b_heldout_phase1.csv`.

# %%
print(pd.crosstab(d3.domain, d3.D_class, margins=True), "\n")
hasP = d3[np.isfinite(d3.P)]
print("units with a P:\n", pd.crosstab(hasP.domain, hasP.D_class, margins=True), "\n")
print("high-D units with P <= 0.1:\n", pd.crosstab(hasP[(hasP.D_class == "high") & (hasP.P <= 0.1)].domain, "count"))

# %% [markdown]
# ## 5. Confirmatory claims C1–C6 (held-out, final)
# Verbatim from `m7b_heldout_phase2_claims.csv`. The point estimate decides; the 90% cluster-bootstrap percentile interval is reported. Report figure F7.

# %%
cl = rd("m7b_heldout_phase2_claims.csv")
print(cl[["claim", "rule", "stat", "ci90_lo", "ci90_hi", "verdict"]].round(4).to_string(index=False))

# %% [markdown]
# ![F7](../report/figures/F7_m7b_claims.png)
#
# **Note (SOURCED, CLAUDE.md §3m; derived in report 3.A.11).** The C1 interval [0.0012, 0.0202] does not contain its point estimate 0.0003. Resampled group-mean norms are biased upward near zero. The point estimate decides, as registered.
#
# Per-unit view: report figure F8.
#
# ![F8](../report/figures/F8_m7b_units.png)

# %% [markdown]
# ## 6. Diagnostics (EXPLORATORY, post hoc, 31 Dec 2026)
# **(a) Per operator** (`m7b_diag_a_operator.csv`): which operators carry C2–C4.

# %%
a = rd("m7b_diag_a_operator.csv")
print(a.pivot_table(index="operator", columns="claim", values="stat").round(3), "\n")
print(a.pivot_table(index="operator", columns="claim", values="n_groups"))

# %% [markdown]
# **(b) P against the observable P̂** (`m7b_diag_b_units.csv`, `m7b_diag_b_gate.csv`). P̂ uses $\hat b = |\theta_{\rm iter} - \theta_{\rm none}|$ and needs no truth.

# %%
u = rd("m7b_diag_b_units.csv"); u = u[np.isfinite(u.P)]
rho, _ = stats.spearmanr(u.P, u.P_hat)
print(f"units with P: {len(u)}; Spearman(P, P_hat) = {rho:.3f}")
print(pd.crosstab(u.P <= 0.1, u.P_hat <= 0.1, rownames=["P <= 0.1"], colnames=["P_hat <= 0.1"]))
print(rd("m7b_diag_b_gate.csv")[["table", "row", "col", "count"]].to_string(index=False))
fig, ax = plt.subplots(figsize=(4.2, 4))
ax.loglog(u.P.clip(lower=1e-25), u.P_hat.clip(lower=1e-25), "o", ms=3)
ax.plot([1e-25, 1e3], [1e-25, 1e3], "k--", lw=0.8); ax.axvline(0.1, color="0.5", lw=0.8); ax.axhline(0.1, color="0.5", lw=0.8)
ax.set_xlabel("P (truth needed)"); ax.set_ylabel("P_hat (observable)"); plt.tight_layout(); plt.show()

# %% [markdown]
# **(c) Fallback rule** (`m7b_diag_c_fallback.csv`): in this rule a group falls back to its one-step result when P̂_g > 0.1 or when fewer than half of its observations converged.

# %%
print(rd("m7b_diag_c_fallback.csv").drop(columns="label").round(3).to_string(index=False))

# %% [markdown]
# **Reading (INFERRED, technical lead, 31 Dec; CLAUDE.md §3m).**
# - Fallback makes things worse. The iterated template beats one-step even where P > 0.1 and where the iteration does not converge. A P̂ above 0.1 marks an incomplete correction, not a harmful one.
# - P̂ agrees with P mostly because $D_{\max}^5$ spans many orders of magnitude, and D_max can be computed before any data are seen.
# - C4 rests on HPm alone.
