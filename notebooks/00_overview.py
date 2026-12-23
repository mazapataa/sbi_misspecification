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
# # 00. Overview: detectable and absorbed misspecification in amortized SBI
#
# Labels used in all notebooks: **SOURCED** (paper and section), **INFERRED** (reasoning shown), **SPECULATIVE**.
#
# ## The project in one page
#
# Amortized SBI trains a posterior q(θ | s) on one simulator (j = 0). If the real process P* differs from it, the posterior can be confidently wrong.
# Detection methods ask whether the data look odd; correction methods change the inference. (SOURCED: `reference/proposal.md` §1, §3.)
#
# To first order, the discrepancy Δ = E_{P*}[s] − μ(θ₀) in summary space splits into two parts (INFERRED, `reference/proposal.md` §2):
#
# - **absorbed**: ΠΔ with Π = (JᵀC⁻¹J)⁻¹JᵀC⁻¹. It lies along the model tangent space (the columns of J), so it shifts θ† − θ₀ while the fit stays acceptable.
# - **detectable**: Δ⊥ = (I − JΠ)Δ. It is orthogonal to the tangent space in the C⁻¹ metric, so it raises goodness-of-fit statistics (noncentrality λ = n·Δ⊥ᵀC⁻¹Δ⊥) but barely moves the parameters.
#
# The detectability ratio γ² = λ / b² does not depend on area for Gaussian summaries. A detection rule can protect a tolerance b_tol = 0.3 at power 0.5 only if γ² ≥ 130 (18 dof, α = 0.05).
# Pilot values for five baryon-like profiles are 0.02–0.97, far below that (SOURCED: CLAUDE.md §3, reproduced in `results/bench/toy_checks_rq1_rq2_rq3.txt`).
#
# | Work package | Question | Hypothesis |
# |---|---|---|
# | WP1 | How detectable are realistic-looking discrepancies (γ²)? | H1 |
# | WP2 | Can influence maps predict the absorbed bias from K ≤ 5 paired runs? | H2 |
# | WP3 | Can prior/posterior-predictive checks plus influence-projected bias classify regimes, and does routing beat always-on remedies? | H3 |

# %% [markdown]
# ## The split in one diagram
#
# Whiten the summary space with C^{-1/2}. The tangent space span(J) is then an ordinary subspace, and Π is the orthogonal projection onto it.
# The figure is a 2-D cartoon (INFERRED: a geometric restatement of the formulas above, not a simulation). Arrow lengths are illustrative.

# %%
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

J = np.array([1.0, 0.35])                     # whitened tangent direction (illustrative)
Jh = J / np.linalg.norm(J)
Delta = np.array([1.6, 1.3])                  # whitened discrepancy (illustrative)
absorbed = (Delta @ Jh) * Jh                  # Pi Delta
detectable = Delta - absorbed                 # Delta_perp

fig, ax = plt.subplots(figsize=(5.2, 4.2))
t = np.linspace(-0.4, 2.2, 2)
ax.plot(t * Jh[0], t * Jh[1], color="0.6", lw=1, ls="--")
ax.text(1.95 * Jh[0], 1.95 * Jh[1] - 0.18, "span(J): what the parameters can mimic", color="0.4", fontsize=8, ha="right")
for vec, start, color, label in [
    (Delta, (0, 0), "k", r"$\Delta$"),
    (absorbed, (0, 0), "C0", r"$\Pi\Delta$ (absorbed)"),
    (detectable, absorbed, "C3", r"$\Delta_\perp$ (detectable)"),
]:
    ax.annotate("", xy=(start[0] + vec[0], start[1] + vec[1]), xytext=start,
                arrowprops=dict(arrowstyle="->", color=color, lw=2))
ax.text(*(Delta + 0.05), r"$\Delta$", fontsize=11)
ax.text(absorbed[0] * 0.5, absorbed[1] * 0.5 - 0.22, r"$\Pi\Delta$: shifts $\theta$, fit stays fine", color="C0", fontsize=9)
ax.text(absorbed[0] + 0.08, absorbed[1] + detectable[1] * 0.5, r"$\Delta_\perp$: raises $\lambda$", color="C3", fontsize=9)
ax.set_xlim(-0.3, 2.4); ax.set_ylim(-0.3, 1.9); ax.set_aspect("equal")
ax.set_xlabel(r"whitened summary axis 1"); ax.set_ylabel(r"whitened summary axis 2")
ax.set_title("Absorbed vs detectable discrepancy")
plt.show()

# %% [markdown]
# ## Map of the notebooks
#
# | Notebook | Milestone | Content |
# |---|---|---|
# | 00_overview | M0 | this page |
# | 01_testbeds | M1 | Gaussian-field testbed, discrepancy profiles, gamma-likelihood check |
# | 02_wp1_geometry_analytic | M2 | pilot table of γ², oracle and rule k_max, P(bias > 0.3σ) |
# | 03_wp1_geometry_simulated | M2 | γ² by summary and area on Gaussian and lognormal fields; H1 verdict |
# | 04_npe_calibration | M3 | NPE coverage and SBC |
# | 05_wp2_influence (05b CNN) | M4–M5 | influence maps against baselines; H2 verdict |
# | 06_wp3_location_model | M6 | regime confusion matrices, routing |
# | 07_wp3_fields_and_heldout | M7 | field testbeds and the sealed held-out family |
# | 08_decisions | M8 | one table per hypothesis |
#
# Decision points DP1–DP3 (end of weeks 1–3) are where work stops and the user is asked.

# %% [markdown]
# ## How to load results
#
# Heavy computations live in `scripts/`, which write to `results/<experiment>/<run_id>/` with `config.yaml`, `meta.json` and `results.parquet` / `arrays.npz`.
# Notebooks load them with `msbi.io.load_run(...)`. That helper is added with the first script that produces a run (M2); `results/` is gitignored.
# For now the only result is the M0 benchmark, read directly:

# %%
root = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
bench = json.loads((root / "results" / "bench" / "bench.json").read_text())
print("machine:", bench["machine"]["cpu"], "|", bench["machine"]["cpu_count"], "cores |", bench["machine"]["ram_gb"], "GB")
print("NPE sample-passes/s:", bench["npe_sample_passes_per_s"])
print("CNN maps/s on CPU:", bench["cnn_maps_per_s_cpu"], "| on MPS:", bench.get("cnn_maps_per_s_mps"))
