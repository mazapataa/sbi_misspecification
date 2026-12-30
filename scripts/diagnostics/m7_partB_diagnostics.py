"""M7 Part B diagnostics: EXPLORATORY, post hoc, not verdicts (CLAUDE.md sec. 3k "Part B diagnostics").

Reads only the saved outputs of the confirmatory Part B run (m7dev_ho, m7mix runs with experiment m7dev_ho, wp1_ho, wp2inf_ho CNN runs);
no simulation, no posterior sampling. Before stratifying, the full-data residual, p* and mixture statistics are recomputed with the
functions below and asserted equal to the confirmatory values (m7_partB_verdicts.remedy_tables / mix50_table), so the strata use the
same definitions. Every output row carries label = "EXPLORATORY (post hoc, not a verdict)".

    python scripts/diagnostics/m7_partB_diagnostics.py

Writes results/summary/m7_partB_diag_{a_residual,a_pstar,a_mixcov,b_strata,c_leakage,d_no_pixel_window,e_h1_gamma2,f_cnn_flag}.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import m7_partB_verdicts as V  # noqa: E402
import make_m7_summary as M  # noqa: E402
import run_m7_partB as P  # noqa: E402
from msbi import io  # noqa: E402

LABEL = "EXPLORATORY (post hoc, not a verdict)"
OUT = ROOT / "results" / "summary"
EXP = "m7dev_ho"
PROFILES = ["H-osc", "H-lowk", "H-floor", "pixel_window", "sparse_artifacts"]
PIS = (0, 0.25, 0.5, 0.75, 1)
STRATA = [(0, 1), (1, 2), (2, 5), (5, np.inf)]
B = V.B


def load_m7():
    M.EXP = EXP
    t, _ = M.load()
    return M.add_inclusion(t)


def load_mix():
    tabs = [io.load_run(d).table for d in io.list_runs(ROOT / "results", "m7mix") if io.load_run(d).config.get("experiment") == EXP]
    t = pd.concat(tabs, ignore_index=True)
    for c in ("cell", "profile"):
        t[c] = t[c].astype(str)
    return t


# ---- the confirmatory definitions (copied from m7_partB_verdicts.remedy_tables / mix50_table; checked against them in main) ----------
def group_bias(t, included_only=True):
    """D1 groups (cell, theta0, profile, m), included at 3 sigma unless included_only=False: uncorrected (none) and corrected (K = 5,
    theta_ref = posterior mean) bias norms, and the matched-A1 floor per (cell, theta0)."""
    d1 = t[(t.cls == "D1") & (t.inc3 if included_only else True)]
    g = ["cell", "theta0_idx", "profile", "amp"]
    bn = d1[d1.variant == "none"].groupby(g)[["err_lnA", "err_n"]].mean()
    bc = d1[d1.variant == "corr_K5_post"].groupby(g)[["err_lnA", "err_n"]].mean().reindex(bn.index)
    out = pd.DataFrame(dict(none_norm=np.linalg.norm(bn, axis=1), corr_norm=np.linalg.norm(bc, axis=1)), index=bn.index).reset_index()
    a1 = t[(t.cls == "A1m") & (t.remedy == "none")].groupby(["cell", "theta0_idx"])[["err_lnA", "err_n"]].mean()
    return out, np.linalg.norm(a1, axis=1)


def residual_row(r, fl, seed=0):
    """Median residual of the groups r against the median floor, with the confirmatory bootstrap (B = 2000, percentile)."""
    rng = np.random.default_rng(seed)
    if len(r) == 0:
        return dict(n_groups=0, residual=np.nan, floor=float(np.median(fl)), margin=np.nan, margin_lo=np.nan, margin_hi=np.nan)
    br = np.array([np.median(r[rng.integers(0, len(r), len(r))]) for _ in range(B)])
    bf = np.array([np.median(fl[rng.integers(0, len(fl), len(fl))]) for _ in range(B)])
    bm = br - bf
    return dict(n_groups=len(r), residual=float(np.median(r)), floor=float(np.median(fl)), margin=float(np.median(r) - np.median(fl)),
                margin_lo=float(np.percentile(bm, 2.5)), margin_hi=float(np.percentile(bm, 97.5)),
                pass_rule=bool(np.median(r) <= np.median(fl) + V.RESID_MARGIN))


def mix_cluster_means(t):
    t = t.copy()
    t["cluster"] = t.cell + "|" + t.theta0_idx.astype(str) + "|" + t.rep.astype(str)
    cols = [f"{m}{X}_{v}" for m in ("err", "c68", "c95") for X in "AD" for v in ("none", "corr", "mix50")]
    cl = t.groupby("cluster")
    return cl[cols].mean(), cl.cell.first().to_numpy()


def mix_stats(t):
    """Point estimates of the p = 0.5 mixture row on the pairs t: coverage error per pi x level, max-over-pi losses, the difference."""
    C, _ = mix_cluster_means(t)
    s = C.mean()
    out = {}
    for pi in PIS:
        for m, nom in (("c68", .68), ("c95", .95)):
            out[f"{m} error at pi={pi}"] = pi * s[f"{m}D_mix50"] + (1 - pi) * s[f"{m}A_mix50"] - nom
    for v in ("none", "corr", "mix50"):
        out[f"max-over-pi loss {v}"] = max(pi * s[f"errD_{v}"] + (1 - pi) * s[f"errA_{v}"] for pi in PIS)
    out["difference"] = out["max-over-pi loss mix50"] - min(out["max-over-pi loss none"], out["max-over-pi loss corr"])
    cov = [out[f"{m} error at pi={pi}"] for pi in PIS for m in ("c68", "c95")]
    out["max |coverage error|"] = float(np.max(np.abs(cov)))
    out["pass_rule"] = bool(out["max |coverage error|"] <= V.COV_TOL and out["difference"] < 0)
    return out


def pstar_summary(ps):
    p = ps[(ps.K == 5) & (ps.gain >= V.PSTAR_MIN_GAIN)]
    inside = (p.pstar >= V.PSTAR_LO) & (p.pstar <= V.PSTAR_HI)
    return dict(n_groups=len(p), n_inside=int(inside.sum()), n_outside=int((~inside).sum()), frac_inside=float(inside.mean()) if len(p) else np.nan,
                pstar_min=p.pstar.min(), pstar_median=p.pstar.median(), pstar_max=p.pstar.max(), pass_rule=bool(len(p) and inside.all()))


def main():
    pd.set_option("display.width", 250, "display.max_columns", 40)
    t, mix = load_m7(), load_mix()
    gb, fl = group_bias(t)
    ps = M.pstar_tables(t)
    # ---- consistency with the confirmatory statistics ---------------------------------------------------------------------------
    conf = V.remedy_tables(EXP)
    cr = conf["residual"].set_index("min_initial_bias").loc[V.RESID_MIN_BIAS]
    mine = residual_row(gb.corr_norm.to_numpy()[gb.none_norm.to_numpy() >= V.RESID_MIN_BIAS], fl)
    assert mine["n_groups"] == cr.n_groups and np.isclose(mine["residual"], cr.residual) and np.isclose(mine["floor"], cr.floor)
    assert pstar_summary(ps)["n_inside"] == int(((conf["pstar"].pstar >= .4) & (conf["pstar"].pstar <= .6)).sum()) and pstar_summary(ps)["n_groups"] == len(conf["pstar"])
    cm = conf["mix50"].set_index("item").value
    assert np.isclose(mix_stats(mix)["max |coverage error|"], cm["max |coverage error| over pi and level"])
    print(f"consistency: residual {mine['residual']:.4f} (n {mine['n_groups']}), p* {pstar_summary(ps)['n_inside']} of {pstar_summary(ps)['n_groups']}, "
          f"mixture {mix_stats(mix)['max |coverage error|']:.4f}: equal to the confirmatory values")

    # ---- (a) per held-out profile ---------------------------------------------------------------------------------------------
    sel = gb.none_norm >= V.RESID_MIN_BIAS
    a_res = pd.DataFrame([dict(label=LABEL, profile=p, n_groups_total=int((gb.profile == p).sum()),
                               **residual_row(gb[sel & (gb.profile == p)].corr_norm.to_numpy(), fl)) for p in PROFILES])
    a_ps = pd.DataFrame([dict(label=LABEL, profile=p, **pstar_summary(ps[ps.profile == p])) for p in PROFILES])
    a_mix = []
    for p in PROFILES:
        s = mix_stats(mix[mix.profile == p])
        a_mix.append(dict(label=LABEL, profile=p, n_pairs=int((mix.profile == p).sum()), **{k: s[f"{k}"] for k in s if "error at" in k},
                          max_abs_coverage_error=s["max |coverage error|"]))
    a_mix = pd.DataFrame(a_mix)

    # ---- (b) by uncorrected bias norm ----------------------------------------------------------------------------------------
    # residual: D1 groups (cell, theta0, profile, m) by their uncorrected bias norm (all groups in the stratum, not only >= 0.5 sigma);
    # p*: the (cell, profile, m) groups of the p* rule, by the mean over theta0 of the group bias norm; mixture: pairs by their D1
    # group's uncorrected bias norm (the mixture's D1 observations are the Part B D1 observations: none reproduced to < 1e-6).
    gnorm = gb.groupby(["cell", "profile", "amp"]).none_norm.mean()
    ps5 = ps[(ps.K == 5) & (ps.gain >= V.PSTAR_MIN_GAIN)].copy()
    ps5["bnorm"] = gnorm.reindex(pd.MultiIndex.from_frame(ps5[["cell", "profile", "amp"]])).to_numpy()
    # the mixture row uses every D1 group (no inclusion rule), so its pairs are stratified by the bias norm of all D1 groups
    gb_all, _ = group_bias(t, included_only=False)
    mixb = mix.merge(gb_all[["cell", "theta0_idx", "profile", "amp", "none_norm"]], on=["cell", "theta0_idx", "profile", "amp"], how="left")
    assert mixb.none_norm.notna().all()
    print(f"D1 groups: {len(gb_all)} in all, {len(gb)} included at 3 sigma (the residual and p* rows use these); the mixture uses all {len(gb_all)}")
    b_rows = []
    for lo, hi in STRATA:
        g_ = gb[(gb.none_norm >= lo) & (gb.none_norm < hi)]
        p_ = ps5[(ps5.bnorm >= lo) & (ps5.bnorm < hi)]
        m_ = mixb[(mixb.none_norm >= lo) & (mixb.none_norm < hi)]
        r = residual_row(g_.corr_norm.to_numpy(), fl)
        ins = (p_.pstar >= V.PSTAR_LO) & (p_.pstar <= V.PSTAR_HI)
        ms = mix_stats(m_) if len(m_) else {}
        worst = max(((k, abs(v)) for k, v in ms.items() if "error at" in k), key=lambda kv: kv[1], default=(None, np.nan))
        b_rows.append(dict(label=LABEL, stratum=f"[{lo}, {hi})", resid_n_groups=r["n_groups"], residual=r["residual"], floor=r["floor"],
                           residual_minus_floor=r["margin"], pstar_n_groups=len(p_), pstar_frac_inside=float(ins.mean()) if len(p_) else np.nan,
                           mix_n_pairs=len(m_), mix_worst_abs_coverage_error=worst[1], mix_worst_item=worst[0]))
    b = pd.DataFrame(b_rows)

    # ---- (c) leakage of the box-projected samples ----------------------------------------------------------------------------
    # The per-observation leakage fraction was not saved by run_m7_dev.py / run_m7_mixture.py (src/ frozen). The only saved trace is the
    # sbi UserWarning "x% of samples drawn with reject_outside_prior=False lie outside the prior support", raised per sampling call only
    # when the fraction exceeds 5% and aggregated without profile or step in meta.json. Per-profile leakage needs a re-run: not done.
    w = pd.DataFrame(V.heldout_meta()["warnings"])
    lw = w[w.message.str.contains("lie outside the prior support")].copy()
    lw["pct"] = lw.message.str.extract(r"^([0-9.]+)%").astype(float)
    c = pd.DataFrame([dict(label=LABEL, profile="all (no per-profile record)", warned_calls=int(lw["count"].sum()),
                           mean_pct_over_warned_calls=float(np.average(lw.pct, weights=lw["count"])),
                           median_pct_over_warned_calls=float(np.repeat(lw.pct, lw["count"]).median()),
                           calls_at_least_99pct=int(lw[lw.pct >= 99]["count"].sum()),
                           note="per-profile leakage not saved; warnings only for calls with > 5% outside; computing it needs a re-run (not done)")])

    # ---- (d) the three failing rows without pixel_window ---------------------------------------------------------------------
    keep = (gb.profile != "pixel_window")
    r_np = residual_row(gb[keep & sel].corr_norm.to_numpy(), fl)
    ps_np = pstar_summary(ps[ps.profile != "pixel_window"])
    mx_np = mix_stats(mix[mix.profile != "pixel_window"])
    d = pd.DataFrame([
        dict(label=LABEL + "; pixel_window removed", row="Remedy: template-corrected bias removal",
             statistic=f"residual {r_np['residual']:.3f} vs floor {r_np['floor']:.3f} + 0.05 (n = {r_np['n_groups']}); margin {r_np['margin']:+.3f} [{r_np['margin_lo']:+.3f}, {r_np['margin_hi']:+.3f}]",
             rule_would_give="PASS" if r_np["pass_rule"] else "FAIL"),
        dict(label=LABEL + "; pixel_window removed", row="Remedy: harm/gain symmetry",
             statistic=f"{ps_np['n_inside']} of {ps_np['n_groups']} groups in [0.4, 0.6]; min {ps_np['pstar_min']:.3f}, median {ps_np['pstar_median']:.3f}, max {ps_np['pstar_max']:.3f}",
             rule_would_give="PASS" if ps_np["pass_rule"] else "FAIL"),
        dict(label=LABEL + "; pixel_window removed", row="Remedy: equal-weight mixture (p = 0.5)",
             statistic=f"max |coverage error| {mx_np['max |coverage error|']:.4f}; max-loss none {mx_np['max-over-pi loss none']:.3f}, corr {mx_np['max-over-pi loss corr']:.3f}, mix {mx_np['max-over-pi loss mix50']:.3f}; difference {mx_np['difference']:+.3f}",
             rule_would_give="PASS" if mx_np["pass_rule"] else "FAIL")])

    # ---- (e) H1: gamma^2 upper limit per held-out profile x field x summary x N ---------------------------------------------
    h1 = V.h1_tables("wp1_ho", "wp1c_ho", PROFILES, amplitude_free=P.AMPLITUDE_FREE)["geometry"]
    e = h1.pivot_table(index=["profile", "field", "summary"], columns="N", values="gamma2_hi", observed=True).reset_index()
    e.columns = [f"N={c}" if isinstance(c, (int, np.integer)) else c for c in e.columns]
    e.insert(0, "label", LABEL)

    # ---- (f) CNN flag: the genuine first-order failures by profile, Wilson interval of the hit rate --------------------------
    from msbi import wp2
    rows, cases = [], []
    for n in ("mps_seed0", "mps_seed1", "mps_seed2"):
        tc, _ = wp2.load_m4(ROOT / "results", experiment=P.CNN_EXPERIMENT, design="paired", where=lambda cfg, n=n: cfg.get("cnn") == n)
        tc["included"] = tc["included_3sigma"]
        tc["field"] = f"lognormal|{n}"
        tc = V.dedupe_amplitude_free(tc, P.AMPLITUDE_FREE)
        for K in (1, 5, 25):
            dk = tc[(tc.K == K) & (tc.design == "paired") & tc.included]
            w_ = dk.pivot_table(index=wp2.CASE, columns="method", values=["bhat_lnA", "bhat_n"])
            gap = np.hypot(w_[("bhat_lnA", "direct")] - w_[("bhat_lnA", "infl_b")], w_[("bhat_n", "direct")] - w_[("bhat_n", "infl_b")])
            flag = gap > 0.25 * np.hypot(w_[("bhat_lnA", "infl_b")], w_[("bhat_n", "infl_b")])
            fail = dk[dk.method == "infl_b"].drop_duplicates(wp2.CASE).set_index(wp2.CASE).first_order_fails.reindex(w_.index).astype(bool)
            fr = pd.DataFrame(dict(flag=flag, fail=fail)).reset_index()
            fr["K"], fr["seed"] = K, n
            cases.append(fr)
    cs = pd.concat(cases, ignore_index=True)
    for K in (1, 5, 25):
        ck = cs[cs.K == K]
        for p in PROFILES + ["O1"]:
            cp = ck[ck.profile == p]
            rows.append(dict(label=LABEL, K=K, profile=p, n_cases=len(cp), genuine_failures=int(cp.fail.sum()), hits=int((cp.fail & cp.flag).sum()),
                             false_alarms=int((~cp.fail & cp.flag).sum())))
        f_, h_ = int(ck.fail.sum()), int((ck.fail & ck.flag).sum())
        lo, hi = wilson(h_, f_)
        rows.append(dict(label=LABEL, K=K, profile="all", n_cases=len(ck), genuine_failures=f_, hits=h_, false_alarms=int((~ck.fail & ck.flag).sum()),
                         hit_rate=h_ / f_ if f_ else np.nan, wilson_lo=lo, wilson_hi=hi))
    f = pd.DataFrame(rows)
    fdet = cs[cs.fail].sort_values(["K", "seed", "profile"])
    assert [int(cs[(cs.K == K)].fail.sum()) for K in (1, 5, 25)] == [7, 7, 7], "genuine failures differ from the confirmatory 7"

    for name, df in (("a_residual", a_res), ("a_pstar", a_ps), ("a_mixcov", a_mix), ("b_strata", b), ("c_leakage", c), ("d_no_pixel_window", d),
                     ("e_h1_gamma2", e), ("f_cnn_flag", f), ("f_cnn_flag_cases", fdet.assign(label=LABEL))):
        df.to_csv(OUT / f"m7_partB_diag_{name}.csv", index=False)
        print(f"\n== {name} ==\n{df.to_string(index=False)}")


def wilson(k, n, z=1.959964):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


if __name__ == "__main__":
    main()
