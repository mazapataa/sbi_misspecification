"""M7b (b): template sensitivity D per profile x summary x field x N at theta0 = (0, 2) (CLAUDE.md sec. 3l).

dDelta/dtheta_k by central differences with step 1 sigma_k (sigma = the unchanged `none` posterior s.d. at the mean base log summary at
theta0, computed as in M7 Part A: 100 maps, raw flow samples, 2000 samples, seed 17), K = 100 paired runs per point (one seed tag for
every point, the base and every profile: common random numbers); Fisher projector Pi at theta0 (J from the same paired base runs, C
from 1,000 base maps, Hartlap); D = spectral norm of A[j, k] = (Pi dDelta/dtheta_k)_j sigma_k / sigma_j (msbi.m7.template_sensitivity),
90% bootstrap interval over the paired runs (B = 1000). Profiles at multiplier m = 1.

  --set dev      the five development profiles S1-S4, T1 (dev)
  --set heldout  the five opened held-out profiles through the Part B driver hook (seal check first); EXPLORATORY
Then (after both sets) the EXPLORATORY check: per held-out profile x summary x field, D (mean over N) x median uncorrected bias (table
a) against post - true (table a), Spearman correlation and figure.

    python scripts/m7b_b_D.py --set dev; python scripts/m7b_b_D.py --set heldout; python scripts/m7b_b_D.py --check
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from msbi import m7, simulate  # noqa: E402

OUT = ROOT / "results" / "summary" / "m7b_b_D.csv"
TH0 = np.array([0.0, 2.0])
K, N_FID, N_SIG, B = 100, 1000, 100, 1000
TAG_PTS, TAG_FID, TAG_SIG = 7100, 7200, 7300
HELDOUT = ["H-osc", "H-lowk", "H-floor", "pixel_window", "sparse_artifacts"]


def run(which):
    import run_m7_dev as RD
    cfg = yaml.safe_load((ROOT / "configs" / "m7_dev.yaml").read_text())
    if which == "heldout":
        import run_m7_partB as P
        pix, ks, _ = P.load_family(ROOT, "all")                      # seal check of both files before any parse
        P.install(pix, ks)
        profiles, label = HELDOUT, "EXPLORATORY (opened held-out family)"
    else:
        profiles, label = list(m7.PROFILES_D1), "dev"
    rows = []
    for field in cfg["fields"]:
        for N in cfg["areas"]:
            spec = simulate.make_spec(N, cfg)
            for summary in cfg["summary_names"]:
                base_ens = RD.load_ensemble(cfg["base_npe_experiment"], field, N, summary, cfg["prior"]["lo"], cfg["prior"]["hi"])
                raw = m7.BoxEnsemble(base_ens, cfg["prior"]["lo"], cfg["prior"]["hi"], project=False)
                xm = m7.summaries_at(field, N, cfg, np.tile(TH0, (N_SIG, 1)), TAG_SIG, summary, spec=spec).mean(0, keepdims=True)
                sigma = m7.posterior_sd(raw, xm, 2000, 17)[0].astype(float)
                s_fid = m7.summaries_at(field, N, cfg, np.tile(TH0, (N_FID, 1)), TAG_FID, summary, spec=spec)
                base_pm = np.zeros((2, 2, K, s_fid.shape[1]))
                alt = {p: np.zeros_like(base_pm) for p in profiles}
                for k in range(2):
                    for s_, sgn in enumerate((-1, 1)):
                        th = np.tile(TH0 + sgn * sigma[k] * np.eye(2)[k], (K, 1))
                        base_pm[k, s_] = m7.summaries_at(field, N, cfg, th, TAG_PTS, summary, spec=spec)
                        for p in profiles:
                            alt[p][k, s_] = m7.summaries_at(field, N, cfg, th, TAG_PTS, summary, p, 1.0, spec=spec)
                for p in profiles:
                    r = m7.template_sensitivity(alt[p] - base_pm, base_pm, s_fid, sigma, B=B, rng=np.random.default_rng(0))
                    A = r["A"]
                    rows.append(dict(label=label, set=which, profile=p, summary=summary, field=field, N=N, sigma_lnA=sigma[0], sigma_n=sigma[1],
                                     D=r["D"], D_lo90=r["D_lo"], D_hi90=r["D_hi"], n_boot_ok=r["n_boot_ok"],
                                     A_lnA_lnA=A[0, 0], A_lnA_n=A[0, 1], A_n_lnA=A[1, 0], A_n_n=A[1, 1]))
                    print(f"{which} {field} N={N} {summary} {p}: D {r['D']:.3f} [{r['D_lo']:.3f}, {r['D_hi']:.3f}]", flush=True)
    new = pd.DataFrame(rows)
    old = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame()
    if len(old):
        old = old[old["set"] != which]
    pd.concat([old, new], ignore_index=True).to_csv(OUT, index=False)


def check():
    from scipy import stats
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = pd.read_csv(OUT)
    a = pd.read_csv(ROOT / "results" / "summary" / "m7b_a_oracle_by_cell.csv")
    a = a[(a.stratum == "all") & (a.n > 0)]
    dm = d[d["set"] == "heldout"].groupby(["profile", "summary", "field"]).D.mean().rename("D_meanN").reset_index()
    m = a.merge(dm, on=["profile", "summary", "field"], how="left")
    assert m.D_meanN.notna().all()
    m["D_x_bias"] = m.D_meanN * m.median_uncorrected_bias
    rho, pv = stats.spearmanr(m.D_x_bias, m.post_minus_true)
    rho_d, pv_d = stats.spearmanr(m.D_meanN, m.post_minus_true)
    m["label"] = "EXPLORATORY (opened held-out family; post hoc)"
    m.to_csv(ROOT / "results" / "summary" / "m7b_b_check_D_vs_gap.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for p, g in m.groupby("profile"):
        ax.scatter(g.D_x_bias, g.post_minus_true, label=p, s=28)
        for r in g.itertuples():
            ax.annotate(f"{r.summary[:2]}/{r.field[0]}", (r.D_x_bias, r.post_minus_true), fontsize=6, xytext=(3, 2), textcoords="offset points")
    ax.set_xscale("symlog", linthresh=0.05)
    ax.axhline(0, color="0.6", lw=0.8)
    ax.set_xlabel("D x median uncorrected bias (sigma)")
    ax.set_ylabel("residual(post) - residual(true) (sigma)")
    ax.set_title(f"EXPLORATORY, opened held-out family: Spearman rho = {rho:.2f} (n = {len(m)})", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures" / "m7b_D_vs_gap.png", dpi=150)
    pd.set_option("display.width", 200)
    print(m[["profile", "summary", "field", "n", "D_meanN", "median_uncorrected_bias", "D_x_bias", "post_minus_true"]].round(3).to_string(index=False))
    print(f"Spearman(D x bias, post - true) = {rho:.3f} (p = {pv:.2g}, n = {len(m)}); Spearman(D, post - true) = {rho_d:.3f} (p = {pv_d:.2g})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["dev", "heldout"])
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.set:
        run(a.set)
    if a.check:
        check()
