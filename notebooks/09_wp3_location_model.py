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
# # 09. M6: WP3 on the location model (analytic grid)
#
# Labels: **SOURCED**, **INFERRED**, **SPECULATIVE**. Loads the run of `scripts/run_wp3.py` (`configs/wp3_location.yaml`, `msbi.regimes`); tables in `results/summary/m6_*.csv`.
# Design and the **DP3 rule were pre-registered in CLAUDE.md §3h before the full-grid run** (commit d80febc). This notebook stops at DP3: it shows the evidence and does not choose the branch.
#
# **Model (SOURCED, CLAUDE.md §2).** x_i ~ N(μ, 1), y_i ~ N(0, 1), μ ~ N(0, τ²), τ = 1. Regimes: A1; D1 contamination (fraction ε at +5), which we map to *absorbed* (the mean shift 5ε is absorbed by μ; the variance excess is detectable); D2 prior-misspecified (μ = ±offset·τ); D3 ȳ shifted by yshift/√n, *detectable but harmless* (y does not inform μ). Mapping of the pilot regimes to the H3 classes: INFERRED (ours). Mixtures have no single true class and are excluded from balanced accuracy.
#
# **Classifiers.** C1: pilot two-check rule (prior-predictive Q ~ χ²₂; model check = x variance combined with the y-mean test by Fisher's rule). C1x: the same with the model check on x only. C2: lookup on (prior flag, model flag, |b̂| ≥ 0.3σ_post), where b̂ = I·Δ̂ is the influence-projected bias of the contamination template scaled by the ε̂ fitted from the excess variance; **used only because the template is known here (paired-template setting, CLAUDE.md §3e)**. C3: gradient boosting on the log p-values, b̂ and ε̂ (upper reference).

# %%
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from pathlib import Path
from msbi import io, regimes as R, plotting
plotting.set_style()
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
S = ROOT / "results" / "summary"
run = io.load_run(io.list_runs(ROOT / "results", "wp3")[-1])
df = run.table
conf, pol = R.scenario_tables(df)
print(run.dir.name, "| batches:", len(df[df.kind == "power"]), "| scenarios:", conf[["n", "eps", "offset", "yshift"]].drop_duplicates().shape[0], "| detectable:", int(conf[conf.classifier == "C2"].detectable.sum()))

# %% [markdown]
# ## 1. Test first: the pilot confusion matrices (seed 7, n = 100, 4,000 datasets per regime)
# SOURCED: `reference/toy_checks_rq1_rq2_rq3.py` gives balanced accuracy 0.696 (model check on x only) and 0.866 (x and y); CLAUDE.md §3 quotes 0.70 and 0.87 ± 0.02. `tests/test_regimes.py` asserts both, and that D3 is labelled D2 74% of the time with the x-only check.

# %%
pilot = R.pilot_confusion()
for k, cm in pilot.items():
    print(k, "balanced accuracy", round(R.balanced_accuracy(cm), 3)); print(pd.DataFrame(cm, index=R.LABELS, columns=R.LABELS).round(3).to_string()); print()

# %% [markdown]
# Reproduced exactly (0.696 and 0.866): the code draws the same random numbers in the same order as the pilot. **INFERRED reading:** D3 is unrecognisable with an x-only model check (the y shift is invisible to it, and it fires the prior check through nȳ²), and the y channel is what moves 0.70 to 0.87.
#
# ## 2. Detectability map and the power of every check, per cell
# A scenario is **detectable** if each regime's own check has power ≥ 0.5 at α = 0.05 (D1: x variance; D2: prior check; D3: y mean). Under A1 every check must reject at α.

# %%
pw = df[df.kind == "power"]
print("A1 rejection rates (alpha = 0.05; s.e. 0.0034):"); print(pw[pw.regime == "A1"][["n", "power_p_prior", "power_p_var", "power_p_y", "power_p_model"]].round(4).to_string(index=False))
print("\nrange of the power of each check over the cells of each regime:")
print(pw[pw.regime.isin(R.LABELS)].groupby("regime")[["power_p_prior", "power_p_var", "power_p_y", "power_p_model"]].agg(["min", "max"]).round(3).to_string())
c2 = conf[conf.classifier == "C2"]
det = c2.pivot_table(index=["eps", "offset"], columns=["n"], values="detectable", aggfunc="mean")
print("\nfraction of (y-shift) cells detectable, by (eps, offset) rows and n columns:"); print(det.round(2).to_string())

# %% [markdown]
# **GoF-power note (CLAUDE.md §3e), reported per cell.** The location model has shift and contamination discrepancies, not suppressions, so the pre-registered expectation (INFERRED) was power ≥ α for every check. The matched checks have power 0.15–1.00 (D2 prior 0.15–1, D1 x-variance 0.21–1, D3 y mean 0.17–1); the unmatched checks sit at α within Monte Carlo noise (0.042–0.058, s.e. 0.0034). The lowest values (0.042, 0.046) are 1.5–2.4 s.e. below 0.05 and appear for checks with no signal; **no check shows power clearly below α**, so the suppression-type effect does not appear here (as expected; it belongs to the field testbeds, M7). Full table: `m6_power_per_cell.csv`.
#
# ## 3. Confusion matrices across the grid (detectable scenarios; mean over scenarios)

# %%
cs = pd.read_csv(S / "m6_classifier_summary.csv")
print(cs[cs.n == "all"][["classifier", "subset", "scenarios", "bal_acc", "bal_lo", "bal_hi", "frac_scenarios_ge_0p8"]].round(3).to_string(index=False))
cm = pd.read_csv(S / "m6_confusion_detectable.csv")
fig, axs = plt.subplots(1, 4, figsize=(13, 3.2))
for ax, clf in zip(axs, ["C1x", "C1", "C2", "C3"]):
    m = cm[(cm.classifier == clf) & (cm.n == "all")].set_index("truth")[[f"pred_{l}" for l in R.LABELS]].to_numpy()
    ax.imshow(m, vmin=0, vmax=1, cmap="Blues"); ax.set_xticks(range(4), R.LABELS); ax.set_yticks(range(4), R.LABELS); ax.grid(False)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=8, color="w" if m[i, j] > 0.5 else "k")
    ax.set_title(f"{clf}: bal. acc. {np.mean(np.diag(m)):.3f}"); ax.set_xlabel("predicted"); ax.set_ylabel("true")
fig.tight_layout(); plt.show()

# %% [markdown]
# ## 4. DP3: C2's balanced accuracy in the detectable scenarios (pre-registered rule: below 0.8 → characterization note)

# %%
d = cs[(cs.classifier == "C2") & (cs.subset == "detectable")]
print(d[["n", "scenarios", "bal_acc", "bal_lo", "bal_hi", "frac_scenarios_ge_0p8", "recall_A1", "recall_D1", "recall_D2", "recall_D3"]].round(3).to_string(index=False))
print("\nper-class recall, detectable scenarios: bootstrap over scenarios (B = 2000, seed 0; m6_recall_bootstrap.csv); chance = 0.25:")
rb = pd.read_csv(S / "m6_recall_bootstrap.csv")
print(rb[rb.classifier.isin(["C1", "C2", "C3"])][["classifier", "cls", "recall", "boot_lo", "boot_hi"]].round(3).to_string(index=False))
x = conf[(conf.classifier == "C2") & conf.detectable]
print("\nC2 balanced accuracy by detectable scenario: min %.3f, median %.3f, max %.3f" % (x.bal_acc.min(), x.bal_acc.median(), x.bal_acc.max()))
print("recall of D3 against yshift and n (C2, detectable):"); print(x.pivot_table(index="yshift", columns="n", values="recall_D3").round(2).to_string())

# %% [markdown]
# **Evidence (SOURCED: this run).** C2's balanced accuracy averaged over the 108 detectable scenarios is **0.846 [0.832, 0.859]** (bootstrap over scenarios), above the 0.8 threshold, so **the pre-registered DP3 rule does not fire on the pooled statistic**. It is not uniformly above: 62% of the detectable scenarios reach 0.8 (min and max above). The weakest class is D3 (recall 0.70), then D1 (0.81); D3 recall follows the power of the y-mean test, because a y shift is only labelled D3 when the test fires (z = 2: recall 0.34–0.38 at power ≈ 0.5; z = 3: 0.71–0.75 at power ≈ 0.85; z = 5: 0.99–1.00). The "detectable at 50% power" criterion therefore admits scenarios in which no classifier built on these checks can reach 0.8 (INFERRED). Recall intervals are the scenario bootstrap (`m6_recall_bootstrap.csv`); Wilson intervals treat the 4,000 datasets of each batch as independent (the A1 batch is shared across scenarios) and are not used for inference (they are 20–70× too narrow for D1 and D3). C1 (0.841) and C2 (0.846) are indistinguishable. **The influence feature is untestable in this model** (SOURCED: `scripts/diagnostics/m6_evidence.py`): b̂ is a deterministic function of the sample variance s² (Spearman ρ = 1.000 for s² > 1, 0.97–0.99 overall because of the clip at 0), the flag |b̂| ≥ 0.3 is exactly a threshold on s², and C1 and C2 give the same label on 99.2–99.4% of datasets. C3 reaches 0.886 on the same scenarios, but its A1 recall is only 0.803 (SOURCED: bootstrap table), so its gain is bought with false alarms on well-specified data.
#
# ## 5. Routing against the always-on remedies
# Remedies: none; prior widening τ → 3τ; contamination-model posterior (ε₀ = 0.05, shift +5). Matching remedy: A1 → none, D1 → robust, D2 → widen, D3 → none. Metrics: mean |posterior-mean error| in units of the unchanged posterior s.d., and coverage error = mean of |HPD68 − 0.68| and |HPD95 − 0.95|; each averaged over the four regimes with equal weight.

# %%
ro = pd.read_csv(S / "m6_routing.csv")
a = ro[(ro.subset == "detectable") & ~ro.policy.str.contains("minus")][["policy", "mean_abs_err", "cov_err", "bias_abs"]].set_index("policy").loc[["always_none", "always_widen", "always_robust", "route_C1", "route_C2", "route_C3", "oracle"]]
print("detectable scenarios:"); print(a.round(4).to_string())
print("\npaired differences against the best always-on remedy (always_robust), bootstrap over scenarios:")
print(ro[(ro.subset == "detectable") & ro.policy.str.contains("minus")][["policy", "mean_abs_err", "mean_abs_err_lo", "mean_abs_err_hi", "cov_err", "cov_err_lo", "cov_err_hi"]].round(4).to_string(index=False))
br = pd.read_csv(S / "m6_routing_by_regime.csv")
print("\nmean |error| by true regime and policy (all single-regime batches):"); print(br.pivot_table(index="regime", columns="policy", values="mean_abs_err").round(3).to_string())
print("\ncoverage error by regime:"); print(br.assign(c=br.cov_err).pivot_table(index="regime", columns="policy", values="cov_err").round(3).to_string())

# %% [markdown]
# **Evidence (SOURCED: this run).** The best always-on remedy is the contamination-model posterior (mean |error| 0.854, coverage error 0.022; prior widening and no change are at 2.0 and 0.15–0.16). **Routing by C2 does not beat it**: mean |error| 0.952, i.e. worse by 0.098 [0.065, 0.135], and coverage error 0.0243 against 0.0223 (difference +0.002 [−0.001, +0.004]: a tie). Routing by C3 (-0.031 [-0.036, -0.026]) and oracle routing (−0.035) do beat it. So the second H3 falsifier (*routing does not beat the best single remedy*) **is met for C1 and C2** in this grid; the first (class recall CI includes chance) is not.
#
# **Why (INFERRED from the by-regime table and the D1 and D2 rows above, not tested by an intervention).** In this model the three regimes differ enormously in harm. D1 is the only regime with a large error under no remedy (4.6σ on average, up to 20σ at n = 400, ε = 0.2); D2 costs 0.1σ at n ≥ 25 (the data swamp the prior: shrinkage error ≈ offset/(1 + n)), and D3 is harmless. Relative to no remedy, the robust posterior costs ≈ 0.01σ under A1, D2 and D3, so "always robust" is nearly free insurance, whereas routing loses wherever D1 is not labelled D1 (C2 recall 0.81). The misses are of two kinds (C2, D1 batches): small ε, where the variance excess is not detected (at ε = 0.01 the data are labelled A1 in 80%, 65% and 31% of the datasets at n = 25, 100, 400), and large ε, where the mean shift 5ε also trips the prior check, so the pilot's (1,1) → D3 map returns D3 (13–15% at ε = 0.2). At n = 400 and ε = 0.2 that 13% of 20σ is what makes routed error 3.5σ against 1.0σ for always-robust. Routing can only win if the matching remedy is better than the always-on one by more than misrouted cases cost, and here the robust remedy is the always-on remedy that is also the D1 remedy.
#
# ## 6. Mixtures (ε = 0.05, offset 4τ, y-shift 3/√n)

# %%
ml = pd.read_csv(S / "m6_mixtures_labels.csv"); mo = pd.read_csv(S / "m6_mixtures_outcomes.csv")
print(ml[ml.n == 100][["regime", "classifier", "pred_A1", "pred_D1", "pred_D2", "pred_D3"]].round(3).to_string(index=False))
print(mo[mo.n == 100].pivot_table(index="regime", columns="policy", values="mean_abs_err").round(3).to_string())

# %% [markdown]
# **Reading (INFERRED).** When two checks fire the pilot's label map returns D3 whatever the mixture (flags (1,1)), so mixtures containing D2 or D3 are labelled D3 and never D1 (e.g. D1+D2: 0% D1 at n = 25); routing then selects "none" and the contamination bias stays. This is a limitation of the four-label map, not of the checks: C3 recovers D1 in part (0.46–0.51 at n = 25).
#
# ## 7. What this does and does not say
# - **DP3:** the pre-registered pooled accuracy rule does not fire (0.846 ≥ 0.8); the routing clause of H3 is falsified for C1/C2 against always-robust. The user chose to continue to M7 (CLAUDE.md §3i). Misroute decomposition (`m6_evidence.py`): true-D1 datasets routed away from robust contribute +0.130 (133% of the 0.098 gap); D2 widening saves 0.026.
# - **Scope (INFERRED):** a one-parameter location model with four hand-picked regimes and one remedy per regime; the remedy menu contains a remedy (robust) that is almost free under the null. Results in the field testbeds (M7) may differ, in particular for the suppression-type GoF power note.
# - The first-order flag appears only through the template-based b̂ (paired-template setting).
