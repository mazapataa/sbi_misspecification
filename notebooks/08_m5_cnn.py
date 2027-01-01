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
# # 08. M5: the CNN summary (post-fix)
#
# > **Banner: the pre-fix tables are superseded.**
# > - The M5 results first committed here came from the old lognormal simulator, exp(g − σ²(θ)/2). That simulator fixed mean(ln x) = −σ²(θ)/2 exactly for every map, a noise-free function of θ (the m5-fix F1 artifact).
# > - The branch `m5-fix` replaced them. It normalises every map by its own mean, retrains the CNN on those maps and reruns M5. It was merged as tag `m5`; see CLAUDE.md §3f (F1–F5, D1–D3).
# > - This notebook shows the **post-fix** results (`results/summary/m5_norm_*.csv`, `m5fix_*.csv`).
# > - The pre-fix tables appear only in the final section, "Superseded", for the record.
#
# Labels: **SOURCED**, **INFERRED**, **SPECULATIVE**. The notebook only **loads** committed tables in `results/summary/`; nothing is trained or simulated here.
#
# **Setting (SOURCED, CLAUDE.md §3f F4).**
# - Maps: lognormal 64², fixed pixel 0.4, per-map normalisation x = exp(g)/mean(exp(g)).
# - Prior: ln A ∈ [−1, 1], n ∈ [1, 3].
# - Network: the 66k-parameter CNN of `reference/bench_cnn.py` with a 16-dimensional output z, trained end to end with a zuko MAF on z. 5×10⁴ maps, 50 epochs, best validation checkpoint; input asinh(x − 1).
# - Seeds: 3 MPS seeds are primary and 1 CPU seed is the cross-check.
# - Influence maps, templates, J and C live in z space.
# - Inclusion: θ† ± 3σ is primary, 4σ secondary.
# - Writers: `scripts/train_cnn.py` (with `M5_DIR=wp2cnn_norm`), `run_wp2_cnn.py`, `run_cnn_gamma2.py`, `m5_gaussianity.py`, `m5fix_map_difference_whitened.py`.

# %%
import numpy as np
import pandas as pd
from pathlib import Path

pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)
root = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
S = root / "results" / "summary"
rd = lambda n: pd.read_csv(S / n)

# %% [markdown]
# ## 1. Device: CPU against MPS (revised criterion, post-fix)
# **Criterion (post hoc revision, set on 28 Dec 2026 before the rerun; CLAUDE.md §3f).** MPS is acceptable if the CPU-versus-MPS difference for one seed is no larger than the seed-to-seed difference. The plan's 0.1 σ_post criterion tested determinism, not device bias.
#
# **Where the results are.**
# - Post-fix: `m5_norm_pairs_device_pairs.csv` (CPU seed 0 against each MPS seed) and `m5_norm_pairs_seeds_mps.csv` (MPS seed-to-seed), both shown below.
# - The plan's reduced-budget check (`m5_mps_check.csv`) and the pre-fix converged comparison (`m5_pairs_mps_vs_cpu_converged.csv`) are in the Superseded section.
# - The earlier version of this notebook looked for `m5_mps_vs_cpu_converged.csv`, a name the script never writes. It therefore skipped the converged comparison without saying so.
#
# **Deviation (recorded in CLAUDE.md §3f D2).** The seed-to-seed spread was measured on MPS only, because only one CPU seed was trained.

# %%
dev = rd("m5_norm_pairs_device_pairs.csv"); seeds = rd("m5_norm_pairs_seeds_mps.csv")
print("CPU seed 0 against each MPS seed:"); print(dev.to_string(index=False))
print("\nMPS seed-to-seed:"); print(seeds.to_string(index=False))
same = dev[(dev.a == "mps_seed0") & (dev.b == "cpu_seed0")].mean_shift_over_sd_mean.iloc[0]
print(f"\nCPU-MPS (seed 0) mean shift {same:.4f} sigma_post; MPS seed-to-seed range {seeds.mean_shift_over_sd_mean.min():.4f}-{seeds.mean_shift_over_sd_mean.max():.4f}"
      f" -> revised criterion {'met' if same <= seeds.mean_shift_over_sd_mean.max() else 'not met'} (<= the seed-to-seed spread)")

# %% [markdown]
# ## 2. Calibration on 5,000 fresh prior-drawn simulations
# The M3 criteria are: each configuration within ±0.02 of nominal at 68% and 95%, and the pooled offset within ±0.01.
#
# **Note.** In the CPU file, the row labelled `ensemble` is the single CPU seed, because only one was trained. The MPS `ensemble` row is the 3-seed mixture.

# %%
cm, cc = rd("m5_norm_cnn_coverage_mps.csv"), rd("m5_norm_cnn_coverage_cpu.csv")
print("MPS:"); print(cm.to_string(index=False)); print("\nCPU:"); print(cc.to_string(index=False))
ms = cm[cm.posterior.str.startswith("mps_seed")]
print(f"\npooled offset over the 3 MPS seeds: HPD68 {ms.hpd68.mean() - 0.68:+.4f}, HPD95 {ms.hpd95.mean() - 0.95:+.4f} (criterion +-0.01)")

# %% [markdown]
# ## 3. DP1 conditional: γ² of the CNN summary (S1–S5, N = 64 only)
# **Rule (CLAUDE.md §3b).** If any S1–S5 cell reaches γ² ≥ 280, re-open M2b with this summary. N > 64 was not run post-fix; that would be an extrapolation beyond the training area.

# %%
g = pd.concat([pd.read_csv(f) for f in sorted(S.glob("m5_norm_cnn_gamma2_*.csv"))], ignore_index=True)
s15 = g[g.profile.isin(["S1", "S2", "S3", "S4", "S5"])]
print(s15.pivot_table(index="profile", columns="cnn", values="gamma2").round(3).to_string())
print(f"\nmax gamma2 over S1-S5 per seed: {s15.groupby('cnn').gamma2.max().round(2).to_dict()}; largest upper 95% limit {s15.gamma2_hi.max():.2f}; "
      f"cells >= 280: {int((s15.gamma2 >= 280).sum())} -> DP1 conditional {'FIRES' if (s15.gamma2 >= 280).any() else 'does not fire'}")

# %% [markdown]
# ## 4. WP2 on the CNN summary (paired K ∈ {1, 5, 25}; flag v2; unpaired K = 5)
# **Cases.** 7 profiles × 5 amplitudes × 5 θ0 per seed, 3σ inclusion.
#
# **Measure.** Median relative error ‖b̂ − b‖/‖b‖ with 95% bootstrap intervals over cases. The band is 0.1 ≤ ‖b‖ ≤ 1.
#
# **Sources.** `m5fix_wp2_cnn_median_error.csv`, `m5fix_wp2_cnn_flag_v2.csv`, `m5fix_wp2_cnn_unpaired_K5.csv`.

# %%
me = rd("m5fix_wp2_cnn_median_error.csv")
for st in ("primary: 3 MPS seeds pooled", "cross-check: CPU seed 0"):
    for sub in ("band", "overall"):
        m = me[(me.set == st) & (me.subset == sub)]
        print(f"{st}, {sub} (n = {m.n_cases.iloc[0]}):")
        print(m.assign(v=m.apply(lambda r: f"{r['median']:.3f} [{r.lo:.3f}, {r.hi:.3f}]", axis=1)).pivot(index="method", columns="K", values="v").to_string(), "\n")
fl = rd("m5fix_wp2_cnn_flag_v2.csv")
print("flag v2:"); print(fl[["set", "design", "K", "n_cases", "n_fail", "hit_rate", "false_alarm"]].to_string(index=False))
up = rd("m5fix_wp2_cnn_unpaired_K5.csv")
up_r = up.assign(**{f"{m}/floor": up[m] / up.curve for m in ("direct", "fisher", "infl_b")})
print("\nunpaired K = 5, measured / floor 1/(|b| sqrt K):"); print(up_r[["set", "bin", "n", "direct/floor", "fisher/floor", "infl_b/floor"]].round(2).to_string(index=False))

# %% [markdown]
# ## 5. Influence-map agreement: unweighted (old) and whitened (headline, D3)
# - Unweighted: ‖I_a − I_b‖/‖I_b‖ (`m5fix_wp2_cnn_map_difference.csv`).
# - Whitened: ‖(I_a − I_b)C^{1/2}‖_F / ‖I_b C^{1/2}‖_F (`m5fix_map_difference_whitened.csv`). This is the headline metric from CLAUDE.md §3f D3.

# %%
md = rd("m5fix_wp2_cnn_map_difference.csv")
print(md.groupby("cnn")[["map_rel_diff", "sigma_lnA", "sigma_n"]].median().round(3).to_string())
w = rd("m5fix_map_difference_whitened.csv")
print("\nmedian over the 5 theta0 (whitened and old unweighted):")
print(w.groupby(["experiment", "field", "N", "summary"])[["whitened", "old_unweighted"]].median().round(3).to_string())

# %% [markdown]
# ## 6. Gaussianity of the whitened summaries (5,000 fiducial maps)
# Source: `m5_norm_gaussianity.csv`.

# %%
gs = rd("m5_norm_gaussianity.csv")
print(gs[["field", "sigma_G2", "summary", "p", "mean_abs_skew", "mean_abs_exkurt", "max_abs_exkurt", "mardia_kurt_ratio", "mardia_kurt_z"]].round(3).to_string(index=False))

# %% [markdown]
# ## Reading (SOURCED: CLAUDE.md §3f F4, D2, D3; the numbers are those printed above)
# - **Device.** The revised criterion is met: the CPU–MPS shift for seed 0 lies within the MPS seed-to-seed range. MPS is the primary CNN device, with the deviation recorded in D2.
# - **Calibration.**
#   - The per-seed coverage is within ±0.02 except MPS seed 1 at HPD68.
#   - The pooled HPD68 offset of the 3 MPS seeds misses ±0.01. It is accepted as a documented conservative property (D2).
#   - The 3-seed mixture over-covers, because the between-seed spread adds width, so WP2 uses single-seed posteriors.
# - **DP1 conditional.** It does not fire: every S1–S5 cell is far below 280 (and below 130), at N = 64 only.
# - **WP2.**
#   - The accuracy clause is met by direct, map (b) and Fisher.
#   - The comparative clause is **not met**: on the CNN, direct beats map (b) at every K.
#   - Map (a) sits between the pass and fail bars.
#   - Flag v2 cannot be tested, because there are 0 genuine first-order failures.
#   - Unpaired, the CNN sits at or below the 1/(|b|√K) floor.
# - **Map difference.** The whitened difference is of the order of map (a)'s bias error. The large unweighted number came from summary directions with tiny variance (D3, INFERRED and confirmed by the metric).
# - **Gaussianity.** The CNN summary is the least Gaussian of the three summaries (Mardia kurtosis ratio).
# - **Correction recorded in D2.** In θ units the CNN biases are about the same before and after the fix; only their σ units changed. The fix removed the CNN's overconfidence, not the shift of its posterior mean.

# %% [markdown]
# ## Superseded: pre-fix M5 tables (old lognormal simulator; kept for the record)
# These tables came from the un-normalised simulator and are **superseded** by sections 1–6 (m5-fix, tag `m5`, CLAUDE.md §3f). They are shown without interpretation.
# - The plan's reduced-budget MPS-versus-CPU check (`m5_mps_check.csv`): CPU and MPS networks, one each, seed 0, 10 epochs.
# - The converged same-seed device pairs (`m5_pairs_mps_vs_cpu_converged.csv`).
# - Coverage (`m5_cnn_coverage_*.csv`), γ² (`m5_cnn_gamma2_*.csv`) and Gaussianity (`m5_gaussianity.csv`).

# %%
print("m5_mps_check.csv:"); print(rd("m5_mps_check.csv").T.to_string(header=False))
print("\nm5_pairs_mps_vs_cpu_converged.csv:"); print(rd("m5_pairs_mps_vs_cpu_converged.csv").to_string(index=False))
for tag in ("cpu", "mps"):
    print(f"\nm5_cnn_coverage_{tag}.csv:"); print(rd(f"m5_cnn_coverage_{tag}.csv").to_string(index=False))
gp = pd.concat([pd.read_csv(f) for f in sorted(S.glob("m5_cnn_gamma2_*.csv"))], ignore_index=True)
print("\nm5_cnn_gamma2_*.csv, max gamma2 over S1-S5 per network and N:")
print(gp[gp.profile.isin(["S1", "S2", "S3", "S4", "S5"])].pivot_table(index="cnn", columns="N", values="gamma2", aggfunc="max").round(3).to_string())
print("\nm5_gaussianity.csv:"); print(rd("m5_gaussianity.csv").round(3).to_string(index=False))
