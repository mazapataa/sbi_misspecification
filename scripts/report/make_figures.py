"""M8 P3: regenerate the report's key figures from saved results (read-only).

Usage: python scripts/report/make_figures.py  [--only F1,F5]

Writes one PNG per figure to report/figures/<name>.png plus a caption file report/figures/<name>.txt.
Every number in a caption is read from the source file in this script (nothing typed by hand).

Sources: committed CSVs in results/summary/ and configs/*.yaml, with two exceptions that are stated in the captions:
  F1 draws its example maps in this script from src/msbi (seeded, milliseconds; illustrative, not a saved result);
  F4 draws its per-seed coverage curves from report/data/F4_coverage_curves.csv (exported once from the gitignored run
     arrays by scripts/report/export_f4_data.py, with their SHA-256 in the header).
The sealed held-out files are never opened.
"""
import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy import stats

from msbi import fields, plotting, spectra

ROOT = Path(__file__).resolve().parents[2]
S = ROOT / "results" / "summary"
OUT = ROOT / "report" / "figures"
THR = yaml.safe_load((ROOT / "configs" / "thresholds.yaml").read_text())
OPC = {"HKt": "C0", "HKm": "C1", "HPb": "C2", "HPm": "C3"}
METHOD = {"infl_b": ("map (b)", "C0", "o"), "direct": ("direct", "C1", "s"), "fisher": ("Fisher", "C2", "^"), "infl_a": ("map (a)", "C3", "v")}


def rel(p):
    return str(Path(p).resolve().relative_to(ROOT))


def save(fig, name, caption):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    (OUT / f"{name}.txt").write_text(caption.strip() + "\n")
    print(f"wrote report/figures/{name}.png (+ .txt)")


def f1_testbed():
    cfg = yaml.safe_load((ROOT / "configs" / "wp2_npe.yaml").read_text())
    N, pix, kmax = 128, cfg["pixel"], cfg["kmax"]
    L = N * pix
    th0 = spectra.TH0
    P0 = lambda k: np.exp(th0[0] - th0[1] * np.log(np.where(np.asarray(k) > 0, k, 1.0)))   # k = 0 is zeroed by the generator
    grid = fields.Grid(N, L)
    seed, nmaps = 20261231, 200
    g = fields.gaussian_field(P0, grid, np.random.default_rng(seed), n=nmaps)
    x = fields.lognormal_from_gaussian(g)
    gb = spectra.lattice(N, L, kmax=kmax).bins()
    edges = gb.edges
    kc = gb.kc
    Pg = fields.binned_power(g, grid, edges)
    Pl = fields.binned_power(x - 1.0, grid, edges)
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.6), gridspec_kw=dict(width_ratios=[1, 1, 1.3]))
    for ax, m, t, cm in ((axs[0], g[0], "Gaussian field g", "RdBu_r"), (axs[1], x[0], "lognormal x = e^g / mean(e^g)", "magma")):
        v = (m.mean() - 3 * m.std(), m.mean() + 3 * m.std())
        im = ax.imshow(m, cmap=cm, vmin=v[0], vmax=v[1], extent=(0, L, 0, L)); ax.grid(False)
        ax.set_title(t); ax.set_xlabel("position"); fig.colorbar(im, ax=ax, fraction=0.046)
    ax = axs[2]
    for P, lab, c in ((Pg, "Gaussian (binned)", "C0"), (Pl, "lognormal, x − 1 (binned)", "C3")):
        mu, sd = P.mean(0), P.std(0)
        ax.errorbar(kc, mu, yerr=sd, fmt="o", ms=3, color=c, label=lab, capsize=2)
    kk = np.geomspace(edges[0], edges[-1], 200)
    ax.plot(kk, P0(kk), "k--", lw=1, label=r"model $P(k)=k^{-2}$ at $\theta_0$")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("k"); ax.set_ylabel("P(k)"); ax.legend(); ax.set_title("power spectra")
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    fig.tight_layout()
    cap = f"""F1. Testbed (illustrative; maps drawn in scripts/report/make_figures.py from src/msbi with seed {seed}, not a saved result).
Left: one Gaussian random field with P(k) = A (k/k0)^-n at theta0 = ({th0[0]:g}, {th0[1]:g}) (k0 = 1), N = {N}, pixel {pix} (configs/wp2_npe.yaml), L = {L:g}.
Middle: the per-map normalised lognormal field x = exp(g)/mean(exp(g)) built from the same g (fields.lognormal_from_gaussian). Colour scale: mean +- 3 s.d. of the map.
Right: binned power spectra (mean +- 1 s.d. over {nmaps} maps; {gb.B} merged lattice bins over [2 k_f, {kmax:g}], k_f = 2 pi / L) of g and of x - 1, with the model spectrum (dashed).
Axes: k in inverse length units of the map (pixel = {pix}); P(k) in the normalisation of fields.binned_power.
Label: illustrative (dev)."""
    save(fig, "F1_testbed", cap)


def f2_wp1():
    src = S / "wp1_geometry_all.csv"
    d = pd.read_csv(src)
    r130, r280 = THR["gamma2_req"]["beta_0.5"], THR["gamma2_req"]["beta_0.9"]
    fig = plotting.plot_gamma2_grid(d, r130, r280)
    s = d[d.profile.isin(["S1", "S2", "S3", "S4", "S5"])]
    top = s.loc[s.gamma2_hi.idxmax()]
    cnt = s.groupby(["field", "summary"]).size()
    cap = f"""F2. WP1 detectability: gamma^2 = lambda / max_k b_k^2 against area for the smooth suppression profiles S1-S5, by field type (rows) and summary (columns: power spectrum, peak counts, wavelet l1).
Points: point estimates; bands: 95% bootstrap intervals (gamma2_lo, gamma2_hi). Dashed: the requirement {r130} (beta = 0.5); dotted: {r280} (beta = 0.9) (configs/thresholds.yaml).
x axis: N (pixels per side, L = 0.4 N), log2; y axis: gamma^2, log scale, dimensionless.
Cells: {len(s)} (profile x N per panel: {int(cnt.min())}-{int(cnt.max())}). Largest upper limit over S1-S5: {top.gamma2_hi:.2f} ({top.profile}, {top.field}, {top.summary}, N = {int(top.N)}), far below {r130}.
Source: {rel(src)}. Label: dev (DP1 evidence; the held-out values are in results/summary/m7_partB_diag_e_h1_gamma2.csv)."""
    save(fig, "F2_wp1_gamma2", cap)


def f3_wp2():
    a, b = S / "m4b_median_error.csv", S / "m5fix_wp2_cnn_median_error.csv"
    npe = pd.read_csv(a); npe = npe[(npe.design == "paired") & (npe.subset == "band")]
    cnn = pd.read_csv(b); cnn = cnn[(cnn.subset == "band") & cnn.set.str.startswith("primary")]
    pas, fail = THR["h2_relative_error"]["pass_max"], THR["h2_relative_error"]["fail_min"]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    lines = []
    for ax, t, title in ((axs[0], npe, "NPE (PS and l1; Gaussian and lognormal)"), (axs[1], cnn, "CNN (3 MPS seeds pooled)")):
        for j, m in enumerate(["infl_b", "direct", "fisher"]):
            g = t[t.method == m].sort_values("K")
            lab, c, mk = METHOD[m]
            off = 1 + 0.06 * (j - 1)
            ax.errorbar(g.K * off, g["median"], yerr=[g["median"] - g.lo, g.hi - g["median"]], fmt=mk + "-", color=c, ms=4, capsize=2, label=lab)
        ax.axhline(pas, color="k", ls="--", lw=1)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks([1, 5, 25]); ax.set_xticklabels(["1", "5", "25"])
        ax.set_xlabel("K (paired template runs)"); ax.set_title(title)
        n = int(t.n_cases.iloc[0])
        k1 = t[t.K == 1].set_index("method")["median"]
        lines.append(f"{title}: {n} band cases; median error at K = 1: map (b) {k1['infl_b']:.3f}, direct {k1['direct']:.3f}, Fisher {k1['fisher']:.3f}.")
    axs[0].set_ylabel("median relative error ||b_hat - b|| / ||b||"); axs[0].legend()
    fig.tight_layout()
    cap = f"""F3. WP2 influence-map accuracy with paired (common-seed) templates: median relative error of the predicted bias against K, on the 0.1-1 sigma band, for map (b) (finite-difference Jacobian), direct (the NPE applied to the K paired runs) and Fisher (F^-1 J^T C^-1 Delta_hat).
Error bars: 95% bootstrap intervals over cases (lo, hi). Dashed: the H2 pass bar {pas} (fail above {fail}; configs/thresholds.yaml). Points are offset slightly in K for legibility.
{chr(10).join(lines)}
Axes: K (log); relative error (log, dimensionless). Sources: {rel(a)} (design = paired, subset = band; Gaussian and lognormal cells after the m5-fix rerun), {rel(b)} (subset = band, set = primary).
Label: dev (M4, M5). The held-out H2 values are in results/summary/m7_partB_verdicts_dev_heldout.csv."""
    save(fig, "F3_wp2_accuracy", cap)


def f4_calibration():
    ens_p, cm, cc = S / "npe_ensemble.csv", S / "m5_norm_cnn_coverage_mps.csv", S / "m5_norm_cnn_coverage_cpu.csv"
    ens = pd.read_csv(ens_p)
    a_, b_ = pd.read_csv(cm), pd.read_csv(cc)
    a_["posterior"] = a_.posterior.replace({"ensemble": "MPS 3-seed mixture"})
    b_ = b_[b_.posterior != "ensemble"]          # the CPU file's 'ensemble' row is a single seed (only one CPU seed was trained)
    cnn = pd.concat([a_, b_], ignore_index=True)
    cur_p = ROOT / "report" / "data" / "F4_coverage_curves.csv"      # written by scripts/report/export_f4_data.py
    cur = pd.read_csv(cur_p, comment="#")
    lv = np.linspace(0, 1, 101)
    fig, axs = plt.subplots(3, 3, figsize=(10, 9.2), sharex=True, sharey=True)
    confs = list(ens[["field", "N", "summary"]].itertuples(index=False, name=None))
    ntest = set()
    for ax, (f, N, s) in zip(axs.ravel(), confs):
        q = cur[(cur.field == f) & (cur.N == N) & (cur.summary == s)]
        for seed, g in q.groupby("seed", sort=False):                   # CSV order = the original drawing order
            ntest.update(g.n_test.unique().tolist())
            ax.plot(g.level, g.coverage, lw=1, alpha=0.8, label=f"seed {seed}")
        e = ens[(ens.field == f) & (ens.N == N) & (ens.summary == s)].iloc[0]
        ax.errorbar([0.68, 0.95], [e.hpd68, e.hpd95], yerr=[2 * e.se68, 2 * e.se95], fmt="ko", ms=4, capsize=2, label="3-seed ensemble")
        ax.set_title(f"{f}, N={N}, {s}")
    ax = axs.ravel()[len(confs)]
    for i, rr in cnn.iterrows():
        ax.plot([0.68, 0.95], [rr.hpd68, rr.hpd95], "o", ms=4, color=f"C{i}", label=rr.posterior)
    ax.set_title("CNN, lognormal N=64 (per seed)")
    for ax in axs.ravel():
        ax.plot([0, 1], [0, 1], "k--", lw=0.8)
        ax.fill_between(lv, lv - 0.02, lv + 0.02, color="0.88", zorder=0)
    axs[0, 0].legend(fontsize=7); axs.ravel()[len(confs)].legend(fontsize=7)
    fig.supxlabel("nominal HPD level"); fig.supylabel("empirical coverage"); fig.tight_layout()
    worst = ens.loc[(ens.hpd68 - 0.68).abs().idxmax()]
    cap = f"""F4. NPE calibration: HPD coverage against nominal level.
Panels 1-8 (one per field x N x summary): lines = per-seed coverage curves on each NPE's held-in test set ({', '.join(str(n) for n in sorted(ntest))} prior-drawn simulations; {rel(cur_p)}, exported from the run arrays results/wp2npe2/*/arrays.npz with their SHA-256 in its header); black points = the 3-seed ensemble at 68% and 95% on {int(ens.n_test.iloc[0])} fresh prior-drawn simulations, +- 2 binomial s.e. (committed: {rel(ens_p)}).
Panel 9: the normalised-map CNN, per seed, at 68% and 95% on 5,000 fresh simulations ({rel(cm)}, {rel(cc)}).
Grey band: +- 0.02 (the M3 ensemble criterion, CLAUDE.md sec. 3c); dashed: the diagonal.
Ensemble pooled offset: HPD68 {ens.pooled_offset_hpd68.iloc[0]:+.4f}, HPD95 {ens.pooled_offset_hpd95.iloc[0]:+.4f}; configurations outside +-0.02: {int(ens.fail.sum())} of {len(ens)} (largest |HPD68 - 0.68|: {worst.field} N = {int(worst.N)} {worst.summary}, {worst.hpd68:.3f}).
CNN HPD68 per seed: {', '.join(f'{p} {h:.3f}' for p, h in zip(cnn.posterior, cnn.hpd68))}.
Label: dev (M3, M5 after the m5-fix rerun)."""
    save(fig, "F4_npe_calibration", cap)


def f5_oracle():
    src = S / "m7_partB_diag_h_oracle_ref.csv"
    d = pd.read_csv(src)
    profs = ["H-osc", "H-lowk", "H-floor", "pixel_window", "sparse_artifacts"]
    strata = ["<1 (from 0.5)", "1-2", "2-5", ">=5"]
    floor = float(d.floor.iloc[0])
    fig, axs = plt.subplots(1, 5, figsize=(14, 3.6), sharey=True)
    for ax, p in zip(axs, profs):
        g = d[(d.profile == p)].set_index("stratum").reindex(strata)
        x = np.arange(len(strata))
        ax.bar(x - 0.2, g.residual_post, 0.4, color="C3", label="one-step (theta_ref = posterior mean)")
        ax.bar(x + 0.2, g.residual_true, 0.4, color="C0", label="oracle (theta_ref = true theta)")
        ax.axhline(floor, color="k", ls="--", lw=1); ax.axhline(floor + 0.05, color="k", ls=":", lw=1)
        ax.set_xticks(x); ax.set_xticklabels([f"{l}\nn={n}" for l, n in zip(["0.5-1", "1-2", "2-5", ">=5"], g.n.fillna(0).astype(int))]); ax.set_title(p); ax.set_yscale("log")
        ax.set_xlabel("uncorrected bias (sigma)")
    axs[0].set_ylabel("residual bias norm (sigma)"); axs[0].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    al = d[(d.profile == "all") & (d.stratum == "all")].iloc[0]
    tot = d[d.stratum == "all"].set_index("profile")
    cap = f"""F5. M7 held-out remedy: residual bias of the template-corrected posterior (K = 5) per held-out profile and uncorrected-bias stratum, with theta_ref = the uncorrected posterior mean (one step, red; the registered remedy) and theta_ref = the true theta (oracle, blue; a diagnosis, not a remedy).
Dashed: pooled matched-A1 floor {floor:.3f}; dotted: floor + 0.05 (the registered bar). Empty strata have no groups (n = 0).
Population: D1 groups included at 3 sigma with uncorrected bias >= 0.5 sigma ({int(al.n)} groups; amplitude-free pixel copies counted once per amplitude, as in the registered analysis). Pooled residual: one-step {al.residual_post:.3f}, oracle {al.residual_true:.3f}. pixel_window: {tot.loc['pixel_window','residual_post']:.3f} -> {tot.loc['pixel_window','residual_true']:.3f}; sparse_artifacts: {tot.loc['sparse_artifacts','residual_post']:.3f} -> {tot.loc['sparse_artifacts','residual_true']:.3f}.
Axes: stratum of the group's uncorrected bias norm (posterior-s.d. units); residual bias norm (posterior-s.d. units, log).
Source: {rel(src)}. Label: EXPLORATORY (post hoc on the opened M7 held-out family; the confirmatory verdict is FAIL, results/summary/m7_partB_verdicts_dev_heldout.csv)."""
    save(fig, "F5_m7_oracle_residual", cap)


def f6_m7b_mechanism():
    a, b = S / "m7b_b_check_D_vs_gap.csv", S / "m7b_s2c_iter_dev.csv"
    d = pd.read_csv(a)
    c = pd.read_csv(b); c = c[(c.table == "contraction") & (c.cls_D == "high")]
    rho, pv = stats.spearmanr(d.D_x_bias, d.post_minus_true)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    ax = axs[0]
    for i, (p, g) in enumerate(d.groupby("profile")):
        ax.scatter(g.D_x_bias.clip(lower=1e-6), g.post_minus_true, s=22, color=f"C{i}", label=p)
    ax.set_xscale("log"); ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("D (mean over N) x median uncorrected bias (sigma)"); ax.set_ylabel("one-step minus oracle residual (sigma)")
    ax.set_title(f"stage 1: Spearman rho = {rho:.2f} (n = {len(d)} cells)"); ax.legend(fontsize=7)
    ax = axs[1]
    cells = c.groupby(["profile", "summary", "field"])
    for i, (k, g) in enumerate(cells):
        g = g.sort_values("t")
        ax.plot(g.t, g.median_error_t, "-o", ms=3, color=f"C{i % 10}", lw=1, label=" ".join(k))
        ax.plot(g.t, g.median_Dt_x_bias.clip(lower=1e-3), ":", color=f"C{i % 10}", lw=1)
        ax.axhline(g.cell_floor.iloc[0], color=f"C{i % 10}", lw=0.5, alpha=0.5)
    ax.set_yscale("log"); ax.set_ylim(5e-4, None); ax.set_xlabel("correction t"); ax.set_ylabel("median |theta_ref - theta| (sigma)")
    ax.set_title("stage 2 (dev): measured (solid) vs D^t x bias (dotted)"); ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    cap = f"""F6. M7b mechanism. Left: per held-out profile x summary x field cell, the gap between the one-step and the oracle residual (post - true, sigma units) against D x median uncorrected bias (D = spectral norm of (Pi dDelta/dtheta_k) sigma_k / sigma_j at theta0 = (0, 2), mean over N; clipped at 1e-6 for the log axis). Spearman rho = {rho:.2f} (p = {pv:.1g}, n = {len(d)} cells), computed here from {rel(a)}. Label: EXPLORATORY (opened M7 held-out family; post hoc).
Right: contraction of the iterated template on the dev high-D cells (cls_D = high; the low-D cells, where one correction already suffices, are omitted): median reference error after t corrections (solid) and the linear prediction D^t x bias (dotted; clipped at 1e-3 for the axis), with each cell's matched-A1 floor (thin horizontal). {cells.ngroups} cells, {int(c.groupby(['profile','summary','field']).n_groups.first().sum())} groups in total. Source: {rel(b)} (table = contraction, cls_D = high). Label: dev.
Axes: left x log (sigma), y sigma; right x correction index, y log (sigma)."""
    save(fig, "F6_m7b_mechanism", cap)


def _rule(r):
    m = re.match(r"\s*(<=|>)\s*([0-9.]+)", str(r))
    return (m.group(1), float(m.group(2))) if m else (None, np.nan)


def f7_claims():
    src = S / "m7b_heldout_phase2_claims.csv"
    d = pd.read_csv(src)
    keys = ["C1", "C2", "C3", "C4", "C5a", "C5b", "C6"]
    rows = [d[d.claim.str.startswith(k + " ")].iloc[0] for k in keys]
    fig, axs = plt.subplots(len(rows), 1, figsize=(8, 1.05 * len(rows) + 0.6))
    lines = []
    for ax, k, r in zip(axs, keys, rows):
        op, bar = _rule(r.rule)
        ax.set_yticks([]); ax.grid(False)
        ax.axvline(bar, color="C3", lw=1.5)
        if np.isfinite(r.stat):
            ax.errorbar([r.stat], [0], xerr=[[max(r.stat - r.ci90_lo, 0)], [max(r.ci90_hi - r.stat, 0)]], fmt="ko", capsize=3)
            ax.plot([r.ci90_lo, r.ci90_hi], [0, 0], "k-", lw=1)
            lo, hi = min(r.ci90_lo, bar, r.stat), max(r.ci90_hi, bar, r.stat)
            pad = 0.15 * (hi - lo)
            ax.set_xlim(lo - pad, hi + pad)
        else:
            ax.text(0.5, 0.5, "UNDEFINED (empty corner)", transform=ax.transAxes, ha="center", va="center")
            ax.set_xlim(bar - 0.05, bar + 0.05)
        ax.set_ylabel(k, rotation=0, ha="right", va="center")
        ax.set_title(f"{r.claim}  [rule {r.rule}; {r.verdict}]", fontsize=7.5, loc="left")
        lines.append(f"{k}: {r.stat:.4f} [{r.ci90_lo:.4f}, {r.ci90_hi:.4f}], rule {r.rule}, {r.verdict}")
    axs[-1].set_xlabel("statistic (sigma units; C6: coverage error)")
    fig.tight_layout()
    npop = int(d.n_groups_population.dropna().iloc[0])
    cap = f"""F7. M7b confirmatory held-out claims: point estimate (black) with the 90% cluster-bootstrap percentile interval (B = 1000 over (unit, theta0, realization)), and the registered bar (red line; the point estimate decides).
{chr(10).join(lines)}
Population: {npop} groups. Each row has its own x scale. The C1 interval does not contain its point estimate: resampled group-mean norms are biased upward near zero (see report section 3.7).
Source: {rel(src)}. Label: confirmatory (held-out; final)."""
    save(fig, "F7_m7b_claims", cap)


def f8_units():
    src = S / "m7b_heldout_phase2_units.csv"
    claims = pd.read_csv(S / "m7b_heldout_phase2_claims.csv")
    pmax = float(re.search(r"P <= ([0-9.]+)", claims[claims.claim.str.startswith("C3 ")].claim.iloc[0]).group(1))
    xbar = _rule(claims[claims.claim.str.startswith("C3 ")].rule.iloc[0])[1]
    d = pd.read_csv(src)
    u = d[np.isfinite(d.P)].copy()
    u["oracle_excess"] = u.iter_excess - u.iter_minus_oracle
    clip = 1e-12
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.9), sharey=True)
    for ax, col, t in zip(axs, ["onestep_excess", "iter_excess", "oracle_excess"], ["one-step", "iterated (T = 5)", "oracle"]):
        for op, g in u.groupby("operator"):
            ax.scatter(g.P.clip(lower=clip), g[col], s=16, color=OPC.get(op, "k"), label=op, alpha=0.8)
        ax.axvline(pmax, color="k", ls="--", lw=1); ax.axhline(xbar, color="k", ls=":", lw=1); ax.axhline(0, color="0.5", lw=0.5)
        ax.set_xscale("log"); ax.set_yscale("symlog", linthresh=0.05); ax.set_title(t); ax.set_xlabel(f"P = D_max^5 x unit median bias (clipped at {clip:g})")
    axs[0].set_ylabel("unit excess over cell floor (sigma)"); axs[0].legend(fontsize=7)
    fig.tight_layout()
    cnt = u.groupby("operator").size()
    nP = int((u.P > pmax).sum())
    cap = f"""F8. M7b held-out units: excess residual over the unit's cell-matched floor (median over the unit's population groups) for the one-step, iterated and oracle template corrections, against the gate P = D_max^5 x unit median bias.
Dashed: P = {pmax:g} (the registered gate); dotted: excess {xbar:g} (the C3 bar). y axis symlog (linear within +-0.05).
Units with a P: {len(u)} of {len(d)} ({', '.join(f'{k} {v}' for k, v in cnt.items())}); with P > {pmax:g}: {nP}. Units without population groups have no P and are not shown.
Oracle excess = iter_excess - iter_minus_oracle (both from the CSV).
Source: {rel(src)}. Label: confirmatory (held-out record; per-unit values are descriptive, the verdicts are the pooled claims of F7)."""
    save(fig, "F8_m7b_units", cap)


FIGS = {"F1": f1_testbed, "F2": f2_wp1, "F3": f3_wp2, "F4": f4_calibration, "F5": f5_oracle, "F6": f6_m7b_mechanism, "F7": f7_claims, "F8": f8_units}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    plotting.set_style()
    for k, f in FIGS.items():
        if not a.only or k in a.only.split(","):
            f()


if __name__ == "__main__":
    main()
