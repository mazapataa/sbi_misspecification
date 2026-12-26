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
# # 08. M5: the CNN summary
#
# Labels: **SOURCED**, **INFERRED**, **SPECULATIVE**. Loads the runs of `scripts/train_cnn.py`, `run_wp2_cnn.py`, `run_cnn_gamma2.py`, `m5_gaussianity.py` and the tables in `results/summary/`.
#
# **Setting.** Lognormal 64² maps (fixed pixel 0.4), wide prior (ln A ∈ [−1, 1], n ∈ [1, 3]), the 66k-parameter CNN of `reference/bench_cnn.py` with a 16-dimensional output, trained end to end with a conditional flow (zuko MAF) on that output; 5×10⁴ maps, 50 epochs (≈ 2.25×10⁶ passes over the training split), best validation checkpoint. Input: asinh(x − 1). The CNN **summary** is z = CNN(map) (16 numbers); influence maps, templates, J and C live in z space; the posterior is the flow q(θ | z). Inclusion rule: **θ† ± 3σ is primary** (registered before any M5 result), 4σ secondary.
# **Device.** The MPS-versus-CPU check (plan criteria) is below; the rule is: if it fails, run on CPU. CPU runs are therefore primary; MPS runs of the same seeds are supplementary.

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
cfg = yaml.safe_load((root / "configs" / "wp2_influence.yaml").read_text())
W = root / "results" / "wp2cnn"
have = lambda n: (W / n / "info.json").exists()
PRIMARY = [n for n in ("cpu_seed0", "cpu_seed1", "cpu_seed2") if have(n)]
SUPP = [n for n in ("mps_seed0", "mps_seed1", "mps_seed2") if have(n)]
print("trained: primary (CPU)", PRIMARY, "| supplementary (MPS)", SUPP)

# %% [markdown]
# ## 1. MPS-versus-CPU check (plan criteria, seed 0, reduced budget of 4.5×10⁵ passes)
# Pass if the posterior means on 200 test maps agree within 0.1 posterior s.d. and the 68% and 95% coverages differ by ≤ 0.03.

# %%
chk = pd.read_csv(S / "m5_mps_check.csv").iloc[0]
print(chk.to_string())
print("\nRESULT:", "PASS" if chk["pass"] else "FAIL (means:", "ok" if chk.pass_means else "no", "; coverage:", "ok" if chk.pass_coverage else "no", ") -> CNN stage on CPU")
conv = S / "m5_mps_vs_cpu_converged.csv"
if conv.exists():
    print("\nsame comparison at the full budget (converged runs, 2,000 check simulations):"); print(pd.read_csv(conv).to_string(index=False))

# %% [markdown]
# **Reading (INFERRED).** At 4.5×10⁵ passes both runs are far from converged (HPD68 0.75–0.80 against 0.68: posteriors too wide), so a trajectory difference between two unconverged runs can dominate; the check is a fair test of "can the MPS reproduce the CPU result at this budget" but not necessarily of the device at convergence. The rule was applied as written. The converged comparison above separates the two.

# %% [markdown]
# ## 2. Calibration of the CNN posteriors: 3-seed ensemble on 5,000 fresh prior-drawn simulations
# Criteria of M3: each configuration within ±0.02 of nominal at 68% and 95% (here: each seed and the ensemble); the pooled offset within ±0.01.

# %%
for tag in ("cpu", "mps"):
    f = S / f"m5_cnn_coverage_{tag}.csv"
    if f.exists():
        c = pd.read_csv(f); print(f"{tag} seeds:"); print(c.to_string(index=False))

# %% [markdown]
# ## 3. DP1 conditional: γ² of the CNN summary on lognormal fields, S1–S5, at all N
# WP1 machinery (2,000 fiducial maps, central differences with common random numbers, Hartlap-corrected C, 200 bootstrap resamplings). The CNN trained at 64² is applied to larger maps through its global pooling: N > 64 is an **extrapolation** beyond the training area. **Rule:** if any S1–S5 cell reaches γ² ≥ 280, re-open M2b with this summary.

# %%
frames = [pd.read_csv(f) for f in sorted(S.glob("m5_cnn_gamma2_*.csv"))]
if frames:
    g = pd.concat(frames); s15 = g[g.profile.isin(["S1", "S2", "S3", "S4", "S5"])]
    for nm, d in s15.groupby("cnn"):
        print(nm); print(d.pivot(index="profile", columns="N", values="gamma2").round(3).to_string())
    print(f"\nmax γ² over S1–S5 and N: {s15.gamma2.max():.3f} (largest upper 95% limit {s15.gamma2_hi.max():.3f}); cells ≥ 280: {int((s15.gamma2 >= 280).sum())}",
          "\n=> DP1 conditional:", "FIRES: re-open M2b" if (s15.gamma2 >= 280).any() else "does not fire (no S1–S5 cell reaches 280)")
    print("\ncontrols (T1 tilt, O1 orthogonal; O1 is read through λ only):"); print(g[g.profile.isin(["T1", "O1"])].pivot_table(index=["cnn", "profile"], columns="N", values="gamma2").round(3).to_string())

# %% [markdown]
# ## 4. WP2 on the CNN summary
# Cases per seed: 7 profiles × 5 amplitudes × 5 θ₀ = 175 (lognormal 64²), inclusion by the 3σ rule. Median relative error ‖b̂ − b‖/‖b‖ with 95% bootstrap intervals over cases; band = 0.1 ≤ ‖b‖ ≤ 1. **The CNN posterior is much tighter than the PS and ℓ1 posteriors**, so most cases have ‖b‖ > 1σ (see below): the band holds a minority of cases.

# %%
def load_seed(name, design):
    t, bands = wp2.load_m4(root / "results", experiment="wp2cnninf", design=design, where=lambda c: c.get("cnn") == name)
    t["included"] = t["included_3sigma"]
    t["field"] = f"lognormal|{name}"
    return t

def pooled(names, design):
    return pd.concat([load_seed(n, design) for n in names], ignore_index=True)

runs_done = {n: any(io.load_run(d).config.get("cnn") == n for d in io.list_runs(root / "results", "wp2cnninf")) for n in PRIMARY + SUPP}
print("WP2 runs available:", runs_done)
for label, names in (("PRIMARY (CPU seeds)", [n for n in PRIMARY if runs_done[n]]), ("SUPPLEMENTARY (MPS seeds)", [n for n in SUPP if runs_done[n]])):
    if not names:
        continue
    tp, tu = pooled(names, "paired"), pooled(names, "unpaired")
    c = tp[(tp.K == 25) & (tp.method == "infl_b")]
    print(f"\n=== {label}: {len(names)} seed(s), {len(c)} cases, included (3σ) {int(c.included.sum())}, (4σ) {int(wp2.included_at(c, 4, cfg['prior']['lo'], cfg['prior']['hi']).sum())}")
    print("‖b‖_σ of included cases: 10/50/90th percentile", np.percentile(c[c.included].btrue_norm, [10, 50, 90]).round(2), "| band cases:", int(((c.btrue_norm >= .1) & (c.btrue_norm <= 1) & c.included).sum()))
    me = wp2.median_error_table(tp, B=500)
    for sub in ("band", "overall"):
        m = me[me["subset"] == sub]
        print(f"paired, {sub} (n = {m.n_cases.iloc[0]}):"); print(m.assign(v=m.apply(lambda r: f"{r['median']:.3f} [{r.lo:.3f}, {r.hi:.3f}]", axis=1)).pivot(index="method", columns="K", values="v").loc[["direct", "fisher", "infl_a", "infl_b"]].to_string())
    print("\nflag v2 (paired), per K:"); print(pd.concat([wp2.flag_v2_table(tp, K=K, design="paired", B=300) for K in (1, 5, 25)]).query("subset == 'all'")[["K", "n_cases", "n_fail", "hit_rate", "false_alarm"]].round(3).to_string(index=False))
    # unpaired K = 5 against the floor 1/(|b| sqrt(K))
    eb = wp2.error_by_bin(tu[tu.K == 5])
    print("\nunpaired, K = 5: median error by |b| bin against the floor 1/(|b|√K):"); print(eb[["bin", "direct", "fisher", "infl_a", "infl_b", "curve", "n"]].round(3).to_string(index=False))
    r = (eb[["direct", "fisher", "infl_b"]].div(eb.curve, axis=0))
    print("measured / floor for direct, Fisher, map (b): range", float(r.min().min().round(2)), "–", float(r.max().max().round(2)), "(the same ratio for the PS and ℓ1 NPEs at N = 64 is in notebook 06)")

# %% [markdown]
# ## 5. Influence-map agreement and posterior width

# %%
rows = []
for d in io.list_runs(root / "results", "wp2cnninf"):
    r = io.load_run(d)
    for k in range(r.config["n_theta0"]):
        Ia, Ib = r.arrays[f"Ia_{k}"], r.arrays[f"Ib_{k}"]
        rows.append(dict(cnn=r.config["cnn"], theta0=k, rel_diff=np.linalg.norm(Ia - Ib) / np.linalg.norm(Ib), sigma_lnA=r.arrays[f"sigma_{k}"][0], sigma_n=r.arrays[f"sigma_{k}"][1]))
md = pd.DataFrame(rows)
print(md.groupby("cnn")[["rel_diff", "sigma_lnA", "sigma_n"]].agg(["median", "min", "max"]).round(3).to_string())
sg = []
for d in io.list_runs(root / "results", "wp2inf"):
    r = io.load_run(d)
    if (r.config["field"], r.config["N"]) == ("lognormal", 64):
        sg += [dict(summary=r.config["summary"], sigma_lnA=r.arrays[f"sigma_{k}"][0], sigma_n=r.arrays[f"sigma_{k}"][1]) for k in range(5)]
print("\nposterior s.d. at lognormal N = 64 (median over θ₀):"); print(pd.DataFrame(sg).groupby("summary").median().round(3).to_string())

# %% [markdown]
# ## 6. Gaussianity of the whitened summaries, and the position of the CNN on the (c) curve
# Per-component skewness and excess kurtosis and Mardia's statistics of the whitened summaries at the fiducial (5,000 maps). The M4b (c) curve: the map difference ‖I_a − I_b‖/‖I_b‖ against σ_G² for PS and ℓ1.

# %%
gs = pd.read_csv(S / "m5_gaussianity.csv")
sc = pd.read_csv(S / "m4b_nongaussian_scan.csv").groupby(["sigma_G2", "summary"]).map_rel_diff.mean().rename("map_rel_diff (M4b c)").reset_index()
gs["sigma_G2r"] = gs.sigma_G2.round(1)
view = gs.assign(s=lambda d: d.summary.str.replace("cnn:.*", "cnn", regex=True))[["field", "sigma_G2", "summary", "p", "mean_abs_skew", "mean_abs_exkurt", "max_abs_exkurt", "mardia_kurt_ratio", "mardia_kurt_z"]]
print(view.round(3).to_string(index=False))
print("\nM4b (c) curve (map difference between estimators (a) and (b)):"); print(sc.pivot(index="sigma_G2", columns="summary", values="map_rel_diff (M4b c)").round(3).to_string())
print("\nCNN: ‖I_a − I_b‖/‖I_b‖ (this notebook, section 5) against its Gaussianity row above; the PS/ℓ1 rows with the same σ_G² = 0.63 give the comparison at the same field.")

# %% [markdown]
# ## Reading (INFERRED, from the tables above; CPU seeds primary)
# - **Device.** The plan's MPS-versus-CPU check fails at the reduced budget and also at the full budget (same seed on the two devices: 0.43–0.52 σ_post mean shift), but **different seeds on the same device differ just as much (0.52–0.66 σ_post)**: the 0.1σ criterion cannot be met by two independently trained networks on any device, so the failure measures model-to-model variability, not a device bias. CPU was used as the rule requires; MPS seeds are equivalent within that variability.
# - **Calibration.** The CNN posteriors are conservative: single seeds HPD68 0.72–0.76 and HPD95 0.96–0.97 (z_std 0.88–1.02), and the 3-seed mixture is worse (HPD68 0.865, HPD95 0.993) because the members disagree by about 0.5σ_post. **The M3 ensemble criteria are not met** (each within ±0.02, pooled ±0.01). WP2 below therefore uses single-seed posteriors; no variance deflation was applied.
# - **Information.** The CNN posterior is 5–10× tighter than PS and ℓ1 at lognormal N = 64 (σ ≈ 0.02 against 0.14–0.22). The PS and ℓ1 summaries are restricted by design to k < 5; the CNN sees the whole map up to the grid's Nyquist scale and the one-point non-Gaussian information of the lognormal field, so the comparison mixes summary content with architecture.
# - **DP1 conditional.** γ² of the CNN summary is below 0.26 for every S1–S5 cell at all N (largest upper limit 0.28) in all three CPU seeds: the conditional **does not fire**; M2b stays closed.
# - **WP2, paired.** Direct (0.025 / 0.016 / 0.008), map (b) (0.027 / 0.016 / 0.012) and Fisher (0.037 / 0.027 / 0.022) are at 1–4% on the band at K = 1 / 5 / 25; map (b) ties direct at K = 1 and 5 and direct is better at K = 25, as for the PS and ℓ1 NPEs. Map (a) fails on the CNN summary (0.51–0.54 on the band) and its disagreement with (b) is ‖I_a − I_b‖/‖I_b‖ ≈ 2 (section 5), well beyond the (c) curve; the CNN summary is also the least Gaussian (Mardia kurtosis ratio 1.10–1.15 against ≤ 1.06 for ℓ1 at σ_G² = 1.0; mean |excess kurtosis| 0.29–0.43 against 0.22 for ℓ1 at the same field), so it lies beyond the right end of the (c) curve, in the direction the curve predicts.
# - **Flag v2** cannot be evaluated: there are no genuine first-order failures among the 525 CNN cases (the NPE's response is linear over every template), so its hit rate is undefined and its false-alarm rate is 0.
# - **Unpaired K = 5.** The CNN does *not* sit on the 1/(|b|√K) floor: measured/floor is 1.4–2.0 for direct, Fisher and map (b), against a median of 0.64 (PS) and 1.01 (ℓ1) at the same field. Its A1 noise floor is at or below 1/√K (per-component s.d. 0.31–0.42 against 0.447), so the excess is not template noise at the fiducial. Candidate (untested): with a posterior 5–10× tighter the same fractional change of the covariance under the alternative is many σ_post, so the noise of the alternative's runs exceeds the fiducial's.
