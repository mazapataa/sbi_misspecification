"""M7 Part B verdicts: the registered sec. 4.4 rules of docs/M7_protocol_DRAFT.md applied mechanically, dev value next to held-out value.

Usage:
    python scripts/m7_partB_verdicts.py --dev                       # dev verdicts from the committed dev CSVs (results/summary)
    python scripts/m7_partB_verdicts.py [--suffix S]                # held-out verdicts from the Part B runs, next to the dev ones

The rules are constants that quote the doc (RULES; a test checks every quote against the doc). Thresholds that live in
configs/thresholds.yaml are read from there. Held-out tables are computed by the same functions that made the dev tables
(evidence.*, wp2.*, make_m7_summary.*, and the sec. 4.4 remedy statistics below, which reproduce scripts/diagnostics/m7_44_stats.py and
m7_mix50_dev.py), with the held-out family in place of S1-S5/T1 (`profiles`). Non-finite counts are printed per table.
Reads no sealed file.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
SUMMARY = ROOT / "results" / "summary"
DOC = ROOT / "docs" / "M7_protocol_DRAFT.md"

# Pass / verdict rules, quoted verbatim from the sec. 4.4 table (row label -> quote).
RULES = {
    "H1, clause 1 (detectability)": "the profile reaches the 130 (β = 0.5) or 280 (β = 0.9) requirement ⇒ Branch A is contradicted for that profile; otherwise it stands",
    "H1, tenfold clause": "≥ 10 anywhere ⇒ clause not falsified for that profile",
    "H1, area clause": "factor > 2 for any profile ⇒ the area clause fails",
    "H2, accuracy": "≤ 0.25 pass, ≥ 0.5 fail, between = intermediate",
    "H2, comparative": "with its 95% interval **entirely below 0, against direct AND Fisher**",
    "H2, unpaired": "ratio ≈ 1 or above (no method meets 0.25 on the band) is the registered expectation; ratio well below 1 would contradict the floor",
    "H2, flag": "hit ≥ 0.8 at false alarms ≤ 10%",
    "Remedy: template-corrected bias removal": "pass: residual ≤ floor + 0.05σ",
    "Remedy: harm/gain symmetry": "pass: p* ∈ [0.4, 0.6] for every such group",
    "Remedy: widen": "pass: (a) negative in **every** truth × cell, and (b) the interval inside [−0.05σ, +0.05σ] for each of the three classes",
    "Remedy: equal-weight mixture (p = 0.5)": "pass: every coverage error (10 values, absolute value) ≤ 0.03 **and** max-loss(mixture) < min(max-loss(none), max-loss(corrected))",
}
_T = yaml.safe_load((ROOT / "configs" / "thresholds.yaml").read_text())
REQ130, REQ280 = _T["gamma2_req"]["beta_0.5"], _T["gamma2_req"]["beta_0.9"]
H2_PASS, H2_FAIL = _T["h2_relative_error"]["pass_max"], _T["h2_relative_error"]["fail_min"]
COV_TOL = _T["coverage_tolerance"]                       # 0.03, the mixture row's coverage bound
TENFOLD, AREA_FACTOR = 10.0, 2.0                         # quoted above
FLAG_HIT, FLAG_FA = 0.8, 0.10
RESID_MARGIN, RESID_MIN_BIAS = 0.05, 0.5
PSTAR_LO, PSTAR_HI, PSTAR_MIN_GAIN = 0.4, 0.6, 0.3
WIDEN_BAND = 0.05
DEV_PROFILES_H1 = ["S1", "S2", "S3", "S4", "S5"]          # the dev DP1/H1 tables use the baryon-like set (CLAUDE.md sec. 3b)
B = 2000


def nonfinite(df):
    return int((~np.isfinite(df.select_dtypes("number").to_numpy(dtype=float))).sum()) if df is not None and len(df) else 0


def nonfinite_report(tables):
    """Non-finite counts per derived table; the half-step gamma^2 column is counted apart: it is NaN by design for N > 128 (the h/2 check
    runs only for N <= 128), and any NaN there at N <= 128 is counted as genuine."""
    out = {}
    for k, v in tables.items():
        if not isinstance(v, pd.DataFrame):
            continue
        if k == "geometry" and "gamma2_h2" in v:
            by_design = int((v.gamma2_h2.isna() & (v.N > 128)).sum())
            out[k] = nonfinite(v) - by_design
            out["geometry: gamma2_h2, by design (N > 128)"] = by_design
        else:
            out[k] = nonfinite(v)
    return out


RAW_M4_COLS = ["bhat_lnA", "bhat_n", "btrue_lnA", "btrue_n", "sigma_lnA", "sigma_n"]
RAW_M7_COLS = ["err_lnA", "err_n", "f_hpd", "mean_lnA", "mean_n", "sigma_lnA", "sigma_n"]


def raw_nonfinite_wp1(exp, root=ROOT / "results"):
    """Non-finite values in the raw simulated summaries (every setting x map) of a WP1 experiment."""
    from msbi import io
    n, runs = 0, 0
    for d in io.list_runs(root, exp):
        r = io.load_run(d)
        runs += 1
        n += sum(int((~np.isfinite(r.arrays[k])).sum()) for k in ("ps", "peaks", "l1") if k in r.arrays)
    if not runs:
        raise FileNotFoundError(f"no runs of {exp}")
    return n


def raw_nonfinite_table(exp, cols, root=ROOT / "results", where=None, meta_key=None):
    """Non-finite values in the per-case / per-observation columns of every run of an experiment (plus the run's own non-finite count)."""
    from msbi import io
    n, runs = 0, 0
    for d in io.list_runs(root, exp):
        r = io.load_run(d)
        if where is not None and not where(r.config):
            continue
        runs += 1
        n += int((~np.isfinite(r.table[[c for c in cols if c in r.table]].to_numpy(dtype=float))).sum())
        if meta_key:
            n += int(r.meta.get(meta_key, 0) or 0)
    if not runs:
        raise FileNotFoundError(f"no runs of {exp}")
    return n


class AmplitudeCopyError(RuntimeError):
    pass


def dedupe_amplitude_free(t, names, key=("field", "N", "summary", "theta0_idx", "profile", "design", "K", "method")):
    """Amplitude-free profiles (the pixel family) are simulated at every m of the grid. Their copies must be bitwise identical; keep m = 1.0
    only. Raises AmplitudeCopyError if a copy differs or m = 1.0 is missing. Other profiles are returned unchanged."""
    m = t.profile.isin(list(names))
    if not m.any():
        return t
    sub = t[m]
    key = [k for k in key if k in sub.columns]
    cols = [c for c in sub.columns if c not in key and c != "amp"]
    ref = sub[sub.amp == 1.0].set_index(key).sort_index()
    if ref.empty:
        raise AmplitudeCopyError(f"amplitude-free profiles {sorted(set(sub.profile))}: no m = 1.0 rows")
    for a, g in sub.groupby("amp"):
        x = g.set_index(key).sort_index()
        if not x.index.equals(ref.index):
            raise AmplitudeCopyError(f"m = {a}: cases differ from m = 1.0")
        for c in cols:
            u, v = x[c].to_numpy(), ref[c].to_numpy()
            same = np.array_equal(u, v, equal_nan=True) if np.issubdtype(u.dtype, np.floating) and np.issubdtype(v.dtype, np.floating) else bool((u == v).all())
            if not same:
                raise AmplitudeCopyError(f"m = {a}: column {c} is not bitwise identical to m = 1.0")
    return pd.concat([t[~m], sub[sub.amp == 1.0]], ignore_index=True)


# ------------------------------------------------------------------------------------------------------------------------------
# tables (same schema for dev CSVs and held-out computation)
# ------------------------------------------------------------------------------------------------------------------------------
def dev_tables():
    r = lambda n: pd.read_csv(SUMMARY / n)
    geo = r("wp1_geometry_all.csv")
    t = dict(geometry=geo[geo.profile.isin(DEV_PROFILES_H1)], hos=r("wp1_hos_over_ps.csv"), area=r("wp1c_corrected_falsifier.csv"))
    me = r("m4b_median_error.csv")
    t["h2_median"], t["h2_unpaired"] = me[me.design == "paired"], me[me.design == "unpaired"]
    t["h2_diff"], t["h2_flag"] = r("m4_paired_difference.csv"), r("m4b_flag_v2.csv")
    cm = r("m5fix_wp2_cnn_median_error.csv")
    t["cnn_median"] = cm[cm.set.str.startswith("primary")]
    cf = r("m5fix_wp2_cnn_flag_v2.csv")
    t["cnn_flag"] = cf[cf.set.str.startswith("primary")]
    t["residual"], t["pstar"] = r("m7_dev_44_residual.csv"), r("m7_dev_44_pstar_groups.csv")
    pa = r("m7_dev_pstar_per_cell.csv")
    t["pstar_all_K5"] = pa[pa.K == 5]
    t["widen_cases"] = r("m7_dev_44_widen_cases.csv")
    pdif = r("m7_dev_paired_differences.csv")
    t["widen_pooled"] = pdif[(pdif.a == "widen") & (pdif.b == "none") & (pdif.metric == "err") & pdif.cls.isin(["A1", "D1", "O1"])]
    t["mix50"] = r("m7_dev_mix50_row.csv")
    t.update(dev_raw_counts())
    return t


def dev_raw_counts(root=ROOT / "results"):
    """Raw non-finite counts of the dev runs behind the dev CSVs (absent runs are skipped, and their rows are then not gated)."""
    out = {}
    for k, fn in (("raw_nf_wp1", lambda: raw_nonfinite_wp1("wp1", root)), ("raw_nf_wp1c", lambda: raw_nonfinite_wp1("wp1c", root)),
                  ("raw_nf_h2", lambda: raw_nonfinite_table("wp2inf", RAW_M4_COLS, root)),
                  ("raw_nf_cnn", lambda: raw_nonfinite_table("m5fix_cnninf", RAW_M4_COLS, root, where=lambda c: c.get("cnn", "").startswith("mps"))),
                  ("raw_nf_m7", lambda: raw_nonfinite_table("m7dev", RAW_M7_COLS, root, meta_key="non_finite")),
                  ("raw_nf_mix", lambda: raw_nonfinite_table("m7mix", ["errA_none", "errD_none", "errA_corr", "errD_corr", "errA_mix50", "errD_mix50", "sD_lnA", "sD_n"],
                                                             root, where=lambda c: c.get("experiment") == "m7dev", meta_key="non_finite"))):
        try:
            out[k] = fn()
        except FileNotFoundError:
            pass
    return out


def h1_tables(exp_phys, exp_ctrl, profiles, root=ROOT / "results", amplitude_free=()):
    from msbi import evidence
    old = evidence.BARYON_LIKE
    evidence.BARYON_LIKE = list(profiles)                # the held-out family takes the place of S1-S5 in the H1 tables
    try:
        df, boots, profs = evidence.load_wp1(root, exp_phys)
        dc, bc, pc = evidence.load_wp1(root, exp_ctrl)
        for x in (df, dc):                                          # WP1 runs one amplitude per profile: no copies may exist
            if x.duplicated(["field", "N", "summary", "profile"]).any():
                raise AmplitudeCopyError("duplicated WP1 rows")
        return dict(raw_nf_wp1=raw_nonfinite_wp1(exp_phys, root), raw_nf_wp1c=raw_nonfinite_wp1(exp_ctrl, root),geometry=df[df.profile.isin(profiles)], hos=evidence.hos_over_ps(df, boots, profs),
                    area=evidence.corrected_area_falsifier(dc, bc, pc))
    finally:
        evidence.BARYON_LIKE = old


FAIL_KEY = ["field", "N", "summary", "theta0_idx", "profile", "amp"]


def failed_case_set(records):
    """{(field, N, summary, theta0_idx, profile, amp)} of the cases recorded as "posterior outside prior box" by the Part B driver."""
    return {(r["field"], int(r["N"]), r["summary"], int(r["theta0_idx"]), r["profile"], float(r["amp"])) for r in records}


def split_failed(t, failed):
    """(primary rows, failed rows): every row of a recorded case leaves the primary table."""
    if not failed or not len(t):
        return t, t.iloc[:0]
    m = np.array([(f, int(n), s_, int(i), p, float(a)) in failed for f, n, s_, i, p, a in t[FAIL_KEY].itertuples(index=False)])
    return t[~m].reset_index(drop=True), t[m].reset_index(drop=True)


def secondary_failed_table(tf_):
    """EXPLORATORY, never used in a verdict: the failed cases, computed with box projection where rejection accepted nothing."""
    if not len(tf_):
        return pd.DataFrame()
    rows = []
    for (f, N, s_, p), g in tf_.groupby(["field", "N", "summary", "profile"]):
        c = g.drop_duplicates(["theta0_idx", "amp"])
        row = dict(label="EXPLORATORY (box projection; not in any verdict)", field=f, N=N, summary=s_, profile=p, failed_cases=len(c),
                   included_4sigma=int(c.included.sum()), included_3sigma=int(c.included_3sigma.sum()), median_btrue_norm=float(c.btrue_norm.median()),
                   max_btrue_norm=float(c.btrue_norm.max()))
        for meth in ("direct", "infl_b", "fisher", "infl_a"):
            for K in (1, 5, 25):
                row[f"{meth}_K{K}_median_rel_err"] = float(g[(g.method == meth) & (g.K == K)].rel_err.median())
        rows.append(row)
    return pd.DataFrame(rows)


def h2_tables(exp, root=ROOT / "results", amplitude_free=(), failed=()):
    from msbi import wp2
    tp, _ = wp2.load_m4(root, experiment=exp, design="paired")
    tu, _ = wp2.load_m4(root, experiment=exp, design="unpaired")
    tp, tu = dedupe_amplitude_free(tp, amplitude_free), dedupe_amplitude_free(tu, amplitude_free)
    failed = set(failed)
    n_cases = len(tp.drop_duplicates(FAIL_KEY))
    tp, tp_f = split_failed(tp, failed)
    tu, _ = split_failed(tu, failed)
    n_fail = len(tp_f.drop_duplicates(FAIL_KEY))
    info = dict(h2_case_n=n_cases, h2_fail_n=n_fail, h2_failed_secondary=secondary_failed_table(tp_f),
                h2_fail_by_profile=tp_f.drop_duplicates(FAIL_KEY).groupby(["field", "N", "summary", "profile"]).size().rename("failed_cases").reset_index()
                if n_fail else pd.DataFrame())
    if not len(tp):                                        # every case failed: the H2 NPE rows are UNDEFINED (verdict_table)
        return info
    raw = int((~np.isfinite(pd.concat([tp, tu])[RAW_M4_COLS].to_numpy(dtype=float))).sum()) if failed else raw_nonfinite_table(exp, RAW_M4_COLS, root)
    me = wp2.median_error_table(tp, B=500)
    mu = wp2.median_error_table(tu, B=500)
    diff = pd.DataFrame([wp2.paired_difference(tp, a, b, K) for K in (1, 5, 25) for a in ("infl_a", "infl_b") for b in ("direct", "fisher")])
    flag = pd.concat([wp2.flag_v2_table(tp, K=K, design="paired", B=500) for K in (1, 5, 25)])
    return dict(h2_median=me, h2_unpaired=mu, h2_diff=diff, h2_flag=flag, raw_nf_h2=raw, **info)


def cnn_tables(exp, names=("mps_seed0", "mps_seed1", "mps_seed2"), root=ROOT / "results", amplitude_free=()):
    from msbi import wp2
    tabs = []
    for n in names:
        try:
            t, _ = wp2.load_m4(root, experiment=exp, design="paired", where=lambda c, n=n: c.get("cnn") == n)
        except ValueError:                               # no run for this seed
            continue
        t["included"] = t["included_3sigma"]
        t["field"] = f"lognormal|{n}"
        tabs.append(dedupe_amplitude_free(t, amplitude_free))
    tp = pd.concat(tabs, ignore_index=True)
    return dict(raw_nf_cnn=raw_nonfinite_table(exp, RAW_M4_COLS, root, where=lambda c: c.get("cnn") in names),cnn_median=wp2.median_error_table(tp, B=500),
                cnn_flag=pd.concat([wp2.flag_v2_table(tp, K=K, design="paired", B=300) for K in (1, 5, 25)]).query("subset == 'all'"))


def remedy_tables(m7_exp, root=ROOT / "results"):
    """The four remedy statistics of sec. 4.4 from a Part A-format run (m7_exp) and its mixture runs (results/m7mix with that experiment)."""
    import make_m7_summary as M
    M.EXP = m7_exp
    t, nf_runs = M.load()
    raw_m7 = int(nf_runs) + int((~np.isfinite(t[RAW_M7_COLS].to_numpy(dtype=float))).sum())
    t = M.add_inclusion(t)
    rng = np.random.default_rng(0)
    # (i) residual bias vs floor (scripts/diagnostics/m7_44_stats.py)
    d1 = t[(t.cls == "D1") & t.inc3]
    g = ["cell", "theta0_idx", "profile", "amp"]
    bn = d1[d1.variant == "none"].groupby(g)[["err_lnA", "err_n"]].mean()
    bc = d1[d1.variant == "corr_K5_post"].groupby(g)[["err_lnA", "err_n"]].mean().reindex(bn.index)
    nn, nc = np.linalg.norm(bn, axis=1), np.linalg.norm(bc, axis=1)
    a1 = t[(t.cls == "A1m") & (t.remedy == "none")].groupby(["cell", "theta0_idx"])[["err_lnA", "err_n"]].mean()
    fl = np.linalg.norm(a1, axis=1)
    rows = []
    for lo_ in (0.5, 1.0, 2.0):
        r = nc[nn >= lo_]
        if len(r) == 0:
            rows.append(dict(min_initial_bias=lo_, n_groups=0, residual=np.nan, floor=float(np.median(fl)), margin=np.nan))
            continue
        br = np.array([np.median(r[rng.integers(0, len(r), len(r))]) for _ in range(B)])
        bf = np.array([np.median(fl[rng.integers(0, len(fl), len(fl))]) for _ in range(B)])
        bm = br - bf
        rows.append(dict(min_initial_bias=lo_, n_groups=len(r), residual=np.median(r), res_lo=np.percentile(br, 2.5), res_hi=np.percentile(br, 97.5),
                         floor=np.median(fl), floor_lo=np.percentile(bf, 2.5), floor_hi=np.percentile(bf, 97.5), margin=np.median(r) - np.median(fl),
                         margin_lo=np.percentile(bm, 2.5), margin_hi=np.percentile(bm, 97.5)))
    out = dict(residual=pd.DataFrame(rows))
    # (ii) p* per group with gain >= 0.3 at K = 5
    ps = M.pstar_tables(t)
    out["pstar_all_K5"] = ps[ps.K == 5].copy() if len(ps) else ps
    out["pstar"] = ps[(ps.K == 5) & (ps.gain >= PSTAR_MIN_GAIN)].copy() if len(ps) else ps
    # (iii) widen: D2 per truth x cell, and the pooled paired differences on A1, D1, O1
    d2 = t[t.cls == "D2"]
    rows = []
    for (cell, a, b_), gg in d2.groupby(["cell", "theta_lnA", "theta_n"]):
        w = gg.pivot_table(index="rep", columns="remedy", values="err")
        d = (w["widen"] - w["none"]).to_numpy()
        bb = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)])
        rows.append(dict(cell=cell, lnA=a, n=b_, diff=d.mean(), lo=np.percentile(bb, 2.5), hi=np.percentile(bb, 97.5)))
    out["widen_cases"] = pd.DataFrame(rows)
    pdif = M.paired_diffs(t)
    out["widen_pooled"] = pdif[(pdif.a == "widen") & (pdif.b == "none") & (pdif.metric == "err") & pdif.cls.isin(["A1", "D1", "O1"])]
    out["mix50"] = mix50_table(m7_exp, root)
    out["raw_nf_m7"] = raw_m7
    out["raw_nf_mix"] = raw_nonfinite_table("m7mix", ["errA_none", "errD_none", "errA_corr", "errD_corr", "errA_mix50", "errD_mix50", "sD_lnA", "sD_n"],
                                            root, where=lambda c: c.get("experiment") == m7_exp, meta_key="non_finite")
    return out


def mix50_table(m7_exp, root=ROOT / "results"):
    """The p = 0.5 mixture row (scripts/diagnostics/m7_mix50_dev.py) from the mixture runs whose config experiment is m7_exp."""
    from msbi import io
    tabs = [io.load_run(d).table for d in io.list_runs(root, "m7mix") if io.load_run(d).config.get("experiment") == m7_exp]
    if not tabs:
        return pd.DataFrame(columns=["item", "value", "lo", "hi"])
    t = pd.concat(tabs, ignore_index=True)
    t["cluster"] = t.cell + "|" + t.theta0_idx.astype(str) + "|" + t.rep.astype(str)
    cols = [f"{m}{X}_{v}" for m in ("err", "c68", "c95") for X in "AD" for v in ("none", "corr", "mix50")]
    cl = t.groupby("cluster")
    C = cl[cols].mean()
    cell = cl.cell.first().to_numpy()
    rng = np.random.default_rng(0)
    parts = [np.where(cell == c)[0] for c in np.unique(cell)]
    idx = np.stack([np.concatenate([p[rng.integers(0, len(p), len(p))] for p in parts]) for _ in range(B)])
    pt, bt = C.mean(), pd.DataFrame({c: C[c].to_numpy()[idx].mean(1) for c in cols})
    pis = (0, .25, .5, .75, 1)
    loss = lambda v, pi: (lambda s: pi * s[f"errD_{v}"] + (1 - pi) * s[f"errA_{v}"])
    cov = lambda m, nom, pi: (lambda s: pi * s[f"{m}D_mix50"] + (1 - pi) * s[f"{m}A_mix50"] - nom)
    rows = []
    for pi in pis:
        for m, nom in (("c68", .68), ("c95", .95)):
            f = cov(m, nom, pi)
            b = f(bt)
            rows.append(dict(item=f"{m} error at pi={pi}", value=f(pt), lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5)))
    mx = lambda v: (lambda s: np.maximum.reduce([loss(v, pi)(s) for pi in pis]))
    res = {}
    for v in ("none", "corr", "mix50"):
        res[v] = (mx(v)(pt), mx(v)(bt))
        rows.append(dict(item=f"max-over-pi loss {v}", value=res[v][0], lo=np.percentile(res[v][1], 2.5), hi=np.percentile(res[v][1], 97.5)))
    d_p = res["mix50"][0] - min(res["none"][0], res["corr"][0])
    d_b = res["mix50"][1] - np.minimum(res["none"][1], res["corr"][1])
    rows.append(dict(item="max-loss(mix50) - min(max-loss(none), max-loss(corr))", value=d_p, lo=np.percentile(d_b, 2.5), hi=np.percentile(d_b, 97.5)))
    errs = np.array([r["value"] for r in rows if "error at" in r["item"]], dtype=float)
    worst = float(np.max(np.abs(errs))) if np.isfinite(errs).all() else np.nan       # never a Python max over NaN
    rows.append(dict(item="max |coverage error| over pi and level", value=worst, lo=np.nan, hi=np.nan))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------------------------------------
# verdicts (one function per sec. 4.4 row; each returns (statistic, verdict))
# ------------------------------------------------------------------------------------------------------------------------------
def v_h1_detect(t):
    g = t["geometry"]
    n_nan = int(g.gamma2_hi.isna().sum()) if len(g) else 0
    g = g[np.isfinite(g.gamma2_hi)] if len(g) else g
    if not len(g):
        return f"no finite rows ({n_nan} non-finite)", "UNDEFINED"
    i = g.gamma2_hi.idxmax()
    r = g.loc[i]
    stat = f"largest upper limit {r.gamma2_hi:.3g} ({r.profile}, {r.field}, {r.summary}, N={int(r.N)}); non-finite upper limits: {n_nan}"
    if (g.gamma2_hi >= REQ280).any():
        return stat, "Branch A CONTRADICTED (280, beta = 0.9)"
    if (g.gamma2_hi >= REQ130).any():
        return stat, "Branch A CONTRADICTED (130, beta = 0.5)"
    return stat, "Branch A STANDS"


def v_h1_tenfold(t):
    h = t["hos"]
    n_nan = int(h.ratio.isna().sum()) if len(h) else 0
    h = h[np.isfinite(h.ratio)] if len(h) else h
    if not len(h):
        return f"no finite rows ({n_nan} non-finite)", "UNDEFINED"
    r = h.loc[h.ratio.idxmax()]
    stat = f"max ratio {r.ratio:.3g} [{r.ratio_lo:.3g}, {r.ratio_hi:.3g}] ({r.profile}, {r.summary}, N={int(r.N)}); cases >= 10: {int((h.ratio >= TENFOLD).sum())} of {len(h)}; non-finite: {n_nan}"
    return stat, ("clause NOT FALSIFIED" if (h.ratio >= TENFOLD).any() else "clause FALSIFIED")


def v_h1_area(t):
    a = t["area"]
    n_nan = int(a.ratio.isna().sum()) if len(a) else 0
    a = a[np.isfinite(a.ratio)] if len(a) else a
    if not len(a):
        return f"no finite rows ({n_nan} non-finite)", "UNDEFINED"
    stat = f"ratio across N {a.ratio.min():.3g}-{a.ratio.max():.3g} (max upper limit {a.ratio_hi.max():.3g})"
    return stat, ("area clause FAILS" if (a.ratio > AREA_FACTOR).any() else "area clause does NOT fail")


def _acc(me, label):
    b = me[(me.subset == "band")]
    if not len(b):
        return f"{label}: no band cases", "UNDEFINED"
    m = b.set_index(["method", "K"])["median"]
    s = ", ".join(f"{meth} " + "/".join(f"{m.get((meth, K), np.nan):.3f}" for K in (1, 5, 25)) for meth in ("infl_b", "direct", "fisher", "infl_a"))
    vb = np.array([m.get(("infl_b", K), np.nan) for K in (1, 5, 25)])
    if np.isnan(vb).any():
        return f"{label} band median, K = 1/5/25: {s}", "UNDEFINED (non-finite map (b) median)"
    verdict = "FAIL" if np.nanmax(vb) >= H2_FAIL else ("PASS" if np.nanmax(vb) <= H2_PASS else "INTERMEDIATE")
    return f"{label} band median, K = 1/5/25: {s}", f"map (b) {verdict}"


def v_h2_acc(t):
    return _acc(t["h2_median"], "NPE")


def v_h2_acc_cnn(t):
    return _acc(t["cnn_median"], "CNN (3 MPS seeds)")


def v_h2_comp(t):
    d = t["h2_diff"]
    d = d[d.a == "infl_b"]
    if not len(d):
        return "no rows", "UNDEFINED"
    s = "; ".join(f"K={int(r.K)} vs {r.b} {r.median_diff:+.4f} [{r.lo:+.4f}, {r.hi:+.4f}]" for _, r in d.iterrows())
    if not np.isfinite(d[["median_diff", "lo", "hi"]].to_numpy(dtype=float)).all():
        return s, "UNDEFINED (non-finite differences)"
    met = {int(K): bool((g.hi < 0).all() and set(g.b) == {"direct", "fisher"}) for K, g in d.groupby("K")}
    return s, ("MET at every K" if all(met.values()) else "NOT MET (K: " + ", ".join(f"{k} {'met' if v else 'not met'}" for k, v in met.items()) + ")")


def v_h2_unpaired(t):
    u = t["h2_unpaired"]
    b = u[(u.subset == "band") & (u.K == 5)]
    b = b[np.isfinite(b["median"])]
    if not len(b):
        return "no band cases", "UNDEFINED"
    best = b.loc[b["median"].idxmin()]
    stat = f"best K=5 band median {best['median']:.3f} ({best.method}); the ratio to the floor is reported, not judged ('well below 1' is not a number)"
    return stat, ("expectation HOLDS (no method meets 0.25)" if best["median"] > H2_PASS else "expectation CONTRADICTED (a method meets 0.25)")


def _flag(f, label):
    f = f[f.subset == "all"] if "subset" in f else f
    f = f[f.design == "paired"] if "design" in f else f                  # the registered flag is paired-only (sec. 3e)
    if not len(f):
        return f"{label}: no rows", "UNDEFINED"
    s = "; ".join(f"K={int(r.K)} hit {r.hit_rate:.2f} FA {r.false_alarm:.3f} (fails {int(r.n_fail)})" for _, r in f.iterrows())
    if (f.n_fail == 0).all():
        return s, "UNDEFINED (no genuine first-order failures)"
    if not np.isfinite(f[["hit_rate", "false_alarm"]].to_numpy(dtype=float)).all():
        return s, "UNDEFINED (hit or false-alarm rate not defined at some K)"
    ok = (f.hit_rate >= FLAG_HIT) & (f.false_alarm <= FLAG_FA)
    return s, ("MET at every K" if ok.all() else "NOT MET")


def v_h2_flag(t):
    return _flag(t["h2_flag"], "NPE")


def v_h2_flag_cnn(t):
    return _flag(t["cnn_flag"], "CNN")


def _nf(df, cols):
    return int((~np.isfinite(df[cols].to_numpy(dtype=float))).sum()) if len(df) else 0


def v_resid(t):
    r = t["residual"]
    r = r[r.min_initial_bias == RESID_MIN_BIAS]
    if not len(r):
        return "no row for groups with initial bias >= 0.5 sigma", "UNDEFINED"
    k = _nf(r, ["residual", "floor"])
    r = r.iloc[0]
    stat = (f"residual {r.residual:.3f} vs floor {r.floor:.3f} + 0.05 (n = {int(r.n_groups)}); margin {r.margin:+.3f} "
            f"[{r.get('margin_lo', np.nan):+.3f}, {r.get('margin_hi', np.nan):+.3f}] (interval reported; point-estimate rule, user 29 Dec)")
    if k:
        return stat, f"UNDEFINED ({k} non-finite values)"
    return stat, ("PASS" if r.residual <= r.floor + RESID_MARGIN else "FAIL")


def v_pstar(t):
    p = t["pstar"]
    pa = t.get("pstar_all_K5", p)
    k = _nf(pa, ["gain", "harm"]) + _nf(p, ["pstar", "gain", "harm"])         # gain <= 0 gives p* = NaN by design; those groups are not in p
    if not len(p) and not k:
        return "no group with gain >= 0.3 sigma", "UNDEFINED"
    inside = ((p.pstar >= PSTAR_LO) & (p.pstar <= PSTAR_HI))
    stat = (f"{int(inside.sum())} of {len(p)} groups in [0.4, 0.6]; min {p.pstar.min():.3f}, median {p.pstar.median():.3f}, max {p.pstar.max():.3f}"
            if len(p) else "no finite group")
    if k:
        return stat, f"UNDEFINED ({k} non-finite values)"
    return stat, ("PASS" if inside.all() else "FAIL")


def v_widen(t):
    c, w = t["widen_cases"], t["widen_pooled"]
    if not len(c) or not len(w):
        return "no rows", "UNDEFINED"
    k = _nf(c, ["diff", "lo", "hi"]) + _nf(w, ["diff", "lo", "hi"])
    s = (f"(a) {int((c['diff'] < 0).sum())} of {len(c)} negative (least negative {c['diff'].max():+.3f}); (b) "
         + ", ".join(f"{r.cls} {r['diff']:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]" for _, r in w.iterrows()))
    if k:
        return s, f"UNDEFINED ({k} non-finite values)"
    a_ok = bool((c["diff"] < 0).all())
    b_ok = bool(((w.lo >= -WIDEN_BAND) & (w.hi <= WIDEN_BAND)).all() and set(w.cls) == {"A1", "D1", "O1"})
    return s, ("PASS" if a_ok and b_ok else f"FAIL ((a) {'ok' if a_ok else 'fails'}, (b) {'ok' if b_ok else 'fails'})")


MIX_COV = [f"{m} error at pi={pi}" for pi in (0, 0.25, 0.5, 0.75, 1) for m in ("c68", "c95")]
MIX_LOSS = ["max-over-pi loss none", "max-over-pi loss corr", "max-over-pi loss mix50"]
MIX_DIFF = "max-loss(mix50) - min(max-loss(none), max-loss(corr))"


def v_mix(t):
    m = t["mix50"]
    if not len(m):
        return "no mixture run", "UNDEFINED"
    v = m.copy()
    v["item"] = v["item"].astype(str).str.replace("pi=0.0", "pi=0", regex=False).str.replace("pi=1.0", "pi=1", regex=False)
    v = v.set_index("item")["value"]
    need = MIX_COV + MIX_LOSS + [MIX_DIFF]
    missing = [x for x in need if x not in v.index]
    vals = np.array([v.get(x, np.nan) for x in need], dtype=float)
    k = int((~np.isfinite(vals)).sum())                                         # explicit check of every value, wherever a NaN sits
    cov = vals[:len(MIX_COV)]
    worst = float(np.max(np.abs(cov))) if np.isfinite(cov).all() else np.nan
    s = (f"max |coverage error| {worst:.4f}; max-loss none {vals[10]:.3f}, corr {vals[11]:.3f}, mix {vals[12]:.3f}; difference {vals[13]:+.3f}"
         + (f"; missing items {missing}" if missing else ""))
    if k:
        return s, f"UNDEFINED ({k} non-finite values)"
    return s, ("PASS" if worst <= COV_TOL and vals[13] < 0 else "FAIL")


ROWS = [("H1, clause 1 (detectability)", v_h1_detect), ("H1, tenfold clause", v_h1_tenfold), ("H1, area clause", v_h1_area),
        ("H2, accuracy", v_h2_acc), ("H2, accuracy", v_h2_acc_cnn), ("H2, comparative", v_h2_comp), ("H2, unpaired", v_h2_unpaired),
        ("H2, flag", v_h2_flag), ("H2, flag", v_h2_flag_cnn),
        ("Remedy: template-corrected bias removal", v_resid), ("Remedy: harm/gain symmetry", v_pstar), ("Remedy: widen", v_widen),
        ("Remedy: equal-weight mixture (p = 0.5)", v_mix)]


ROW_INPUTS = {"v_h1_detect": ["raw_nf_wp1"], "v_h1_tenfold": ["raw_nf_wp1"], "v_h1_area": ["raw_nf_wp1c"], "v_h2_acc": ["raw_nf_h2"],
              "v_h2_acc_cnn": ["raw_nf_cnn"], "v_h2_comp": ["raw_nf_h2"], "v_h2_unpaired": ["raw_nf_h2"], "v_h2_flag": ["raw_nf_h2"],
              "v_h2_flag_cnn": ["raw_nf_cnn"], "v_resid": ["raw_nf_m7"], "v_pstar": ["raw_nf_m7"], "v_widen": ["raw_nf_m7"], "v_mix": ["raw_nf_mix"]}


H2_NPE_ROWS = ("v_h2_acc", "v_h2_comp", "v_h2_unpaired", "v_h2_flag")      # the CNN posterior has no rejection step, so it cannot fail


def verdict_table(tables):
    """One verdict per row. A row whose raw inputs (per map / case / observation) hold non-finite values is UNDEFINED whatever its statistic."""
    out = []
    for label, fn in ROWS:
        try:
            s, v = fn(tables)
        except KeyError as e:
            s, v = f"table missing: {e}", "UNDEFINED"
        except Exception as e:                                         # noqa: BLE001  shown, never hidden
            s, v = f"{type(e).__name__}: {e}", "ERROR"
        raw = {k: tables[k] for k in ROW_INPUTS[fn.__name__] if k in tables}
        k_raw = sum(int(x) for x in raw.values())
        fails = None
        if fn.__name__ in H2_NPE_ROWS and "h2_case_n" in tables:
            nc, nf = int(tables["h2_case_n"]), int(tables["h2_fail_n"])
            fails = f"{nf} of {nc} cases"
            if nc > 0 and nf == nc:
                s, v = f"all {nc} cases failed", f"UNDEFINED (all {nc} cases: posterior outside prior box)"
        if k_raw > 0:
            v = f"UNDEFINED ({k_raw} non-finite inputs)"
        out.append(dict(row=label, check=fn.__name__, statistic=s, verdict=v, raw_nonfinite=k_raw if raw else None, sampling_failures=fails))
    return pd.DataFrame(out)


def heldout_tables(suffix="", root=ROOT / "results"):
    """Held-out tables from the Part B runs. A step that was not run leaves its rows UNDEFINED; an amplitude-copy mismatch aborts."""
    import run_m7_partB as P
    meta = heldout_meta(suffix, root)
    prof, af = meta["profiles"], meta.get("amplitude_free_profiles", [])
    t, nf = {}, {}
    for name, fn in (("h1", lambda: h1_tables("wp1_ho" + suffix, "wp1c_ho" + suffix, prof, root, af)),
                     ("h2", lambda: h2_tables("wp2inf_ho" + suffix, root, af, failed_case_set(meta.get("sampling_failures", {}).get("records", [])))), ("cnn", lambda: cnn_tables(P.CNN_EXPERIMENT + suffix, root=root, amplitude_free=af)),
                     ("remedy", lambda: remedy_tables("m7dev_ho" + suffix, root))):
        try:
            t.update(fn())
        except (ValueError, FileNotFoundError, KeyError) as e:
            nf[name] = f"not available: {type(e).__name__}: {e}"
    return t, nf


def heldout_meta(suffix="", root=ROOT / "results"):
    import json
    runs = sorted((root / ("m7partB" + suffix)).glob("*/meta.json"), key=lambda p: p.stat().st_mtime)
    if not runs:
        raise FileNotFoundError("no Part B run")
    return json.loads(runs[-1].read_text())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--suffix", default="")
    a = ap.parse_args(argv)
    pd.set_option("display.width", 250, "display.max_colwidth", 200)
    dev = verdict_table(dev_tables())
    print("Rules (quoted from docs/M7_protocol_DRAFT.md sec. 4.4):")
    for k, v in RULES.items():
        print(f"  {k}: {v}")
    if a.dev:
        print("\nDEV verdicts (from the committed dev CSVs):")
        for _, r in dev.iterrows():
            print(f"  {r.row:42s} {r.verdict:40s} | {r.statistic}")
        dt = dev_tables()
        print("\nnon-finite values in the dev tables:", nonfinite_report(dt))
        print("raw non-finite inputs of the dev runs:", {k: v for k, v in dt.items() if k.startswith("raw_nf")})
        return dev
    held, missing = heldout_tables(a.suffix)
    ho = verdict_table(held)
    both = dev[["row", "check", "verdict", "statistic"]].rename(columns={"verdict": "dev_verdict", "statistic": "dev_value"})
    both["heldout_verdict"], both["heldout_value"] = ho.verdict.to_numpy(), ho.statistic.to_numpy()
    both["heldout_sampling_failures"] = ho.sampling_failures.to_numpy()
    print("\nVERDICTS: dev | held-out")
    for _, r in both.iterrows():
        fl = f"   [sampling failures: {r.heldout_sampling_failures}]" if r.heldout_sampling_failures else ""
        print(f"  {r.row:42s} dev: {r.dev_verdict:32s} held-out: {r.heldout_verdict}{fl}\n      dev value:      {r.dev_value}\n      held-out value: {r.heldout_value}")
    print("\nnon-finite values in the held-out tables:", nonfinite_report(held))
    print("raw non-finite inputs of the held-out runs:", {k: v for k, v in held.items() if k.startswith("raw_nf")})
    meta = heldout_meta(a.suffix)
    print("\nsentinel:", json.dumps(meta.get("sentinel", {})))
    print(f"warnings captured during Part B ({sum(w['count'] for w in meta.get('warnings', []))} in all):")
    for w in meta.get("warnings", []):
        print(f"  {w['count']:6d}  {w['category']}: {w['message'][:150]}  [{w['location']}]")
    sf = meta.get("sampling_failures", {})
    print("\nsampling failures (posterior outside prior box) per field x N x summary x profile:", json.dumps(sf.get("by_cell_profile", [])))
    acc = meta.get("acceptance", {})
    print(f"\nacceptance of the rejection calls ({acc.get('n_calls', 0)} posterior calls; rule {acc.get('rule')}):")
    for g in acc.get("by_cell_profile_call", []):
        if g["profile"] is not None and (g["outcomes"].keys() - {"ok"} or (g["acc_min"] is not None and g["acc_min"] < 1e-2)):
            print(f"  {g['field']} N={g['N']} {g['summary']} {g['profile']} {g['call']}: calls {g['calls']}, min acceptance {g['acc_min']}, "
                  f"< 1% in {g['n_acc_below_1pct']}, outcomes {g['outcomes']}")
    if "h2_fail_by_profile" in held and len(held["h2_fail_by_profile"]):
        print(held["h2_fail_by_profile"].to_string(index=False))
    sec = held.get("h2_failed_secondary")
    print("\nSECONDARY TABLE, EXPLORATORY (failed cases resampled by box projection; never fed into a verdict):")
    print(sec.to_string(index=False) if sec is not None and len(sec) else "  no failed cases")
    if sec is not None and len(sec):
        out = ROOT / "results" / ("m7partB" + a.suffix) / "secondary_failed_cases.csv"
        sec.to_csv(out, index=False)
    both.to_csv(ROOT / "results" / ("m7partB" + a.suffix) / "verdicts_dev_heldout.csv", index=False)
    if missing:
        print("steps without results:", missing)
    return both


if __name__ == "__main__":
    main()
