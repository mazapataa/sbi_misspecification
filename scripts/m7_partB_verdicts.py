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
    t["widen_cases"] = r("m7_dev_44_widen_cases.csv")
    pdif = r("m7_dev_paired_differences.csv")
    t["widen_pooled"] = pdif[(pdif.a == "widen") & (pdif.b == "none") & (pdif.metric == "err") & pdif.cls.isin(["A1", "D1", "O1"])]
    t["mix50"] = r("m7_dev_mix50_row.csv")
    return t


def h1_tables(exp_phys, exp_ctrl, profiles, root=ROOT / "results"):
    from msbi import evidence
    old = evidence.BARYON_LIKE
    evidence.BARYON_LIKE = list(profiles)                # the held-out family takes the place of S1-S5 in the H1 tables
    try:
        df, boots, profs = evidence.load_wp1(root, exp_phys)
        dc, bc, pc = evidence.load_wp1(root, exp_ctrl)
        return dict(geometry=df[df.profile.isin(profiles)], hos=evidence.hos_over_ps(df, boots, profs),
                    area=evidence.corrected_area_falsifier(dc, bc, pc))
    finally:
        evidence.BARYON_LIKE = old


def h2_tables(exp, root=ROOT / "results"):
    from msbi import wp2
    tp, _ = wp2.load_m4(root, experiment=exp, design="paired")
    tu, _ = wp2.load_m4(root, experiment=exp, design="unpaired")
    me = wp2.median_error_table(tp, B=500)
    mu = wp2.median_error_table(tu, B=500)
    diff = pd.DataFrame([wp2.paired_difference(tp, a, b, K) for K in (1, 5, 25) for a in ("infl_a", "infl_b") for b in ("direct", "fisher")])
    flag = pd.concat([wp2.flag_v2_table(tp, K=K, design="paired", B=500) for K in (1, 5, 25)])
    return dict(h2_median=me, h2_unpaired=mu, h2_diff=diff, h2_flag=flag)


def cnn_tables(exp, names=("mps_seed0", "mps_seed1", "mps_seed2"), root=ROOT / "results"):
    from msbi import wp2
    tabs = []
    for n in names:
        try:
            t, _ = wp2.load_m4(root, experiment=exp, design="paired", where=lambda c, n=n: c.get("cnn") == n)
        except ValueError:                               # no run for this seed
            continue
        t["included"] = t["included_3sigma"]
        t["field"] = f"lognormal|{n}"
        tabs.append(t)
    tp = pd.concat(tabs, ignore_index=True)
    return dict(cnn_median=wp2.median_error_table(tp, B=500),
                cnn_flag=pd.concat([wp2.flag_v2_table(tp, K=K, design="paired", B=300) for K in (1, 5, 25)]).query("subset == 'all'"))


def remedy_tables(m7_exp, root=ROOT / "results"):
    """The four remedy statistics of sec. 4.4 from a Part A-format run (m7_exp) and its mixture runs (results/m7mix with that experiment)."""
    import make_m7_summary as M
    M.EXP = m7_exp
    t, nf_runs = M.load()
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
    out["non_finite_in_runs"] = nf_runs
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
    worst = max(abs(r["value"]) for r in rows if "error at" in r["item"])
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


def v_resid(t):
    r = t["residual"]
    r = r[r.min_initial_bias == RESID_MIN_BIAS]
    if not len(r) or not np.isfinite(r.residual.iloc[0]):
        return "no groups with initial bias >= 0.5 sigma", "UNDEFINED"
    r = r.iloc[0]
    stat = (f"residual {r.residual:.3f} vs floor {r.floor:.3f} + 0.05 (n = {int(r.n_groups)}); margin {r.margin:+.3f} "
            f"[{r.get('margin_lo', np.nan):+.3f}, {r.get('margin_hi', np.nan):+.3f}] (interval reported; point-estimate rule, user 29 Dec)")
    return stat, ("PASS" if r.residual <= r.floor + RESID_MARGIN else "FAIL")


def v_pstar(t):
    p = t["pstar"]
    if not len(p):
        return "no group with gain >= 0.3 sigma", "UNDEFINED"
    inside = ((p.pstar >= PSTAR_LO) & (p.pstar <= PSTAR_HI))
    stat = f"{int(inside.sum())} of {len(p)} groups in [0.4, 0.6]; min {p.pstar.min():.3f}, median {p.pstar.median():.3f}, max {p.pstar.max():.3f}"
    return stat, ("PASS" if inside.all() else "FAIL")


def v_widen(t):
    c, w = t["widen_cases"], t["widen_pooled"]
    if not len(c) or not len(w):
        return "no rows", "UNDEFINED"
    a_ok = bool((c["diff"] < 0).all())
    b_ok = bool(((w.lo >= -WIDEN_BAND) & (w.hi <= WIDEN_BAND)).all() and set(w.cls) == {"A1", "D1", "O1"})
    s = (f"(a) {int((c['diff'] < 0).sum())} of {len(c)} negative (least negative {c['diff'].max():+.3f}); (b) "
         + ", ".join(f"{r.cls} {r['diff']:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]" for _, r in w.iterrows()))
    return s, ("PASS" if a_ok and b_ok else f"FAIL ((a) {'ok' if a_ok else 'fails'}, (b) {'ok' if b_ok else 'fails'})")


def v_mix(t):
    m = t["mix50"]
    if not len(m):
        return "no mixture run", "UNDEFINED"
    v = m.set_index("item")
    worst = v.loc["max |coverage error| over pi and level", "value"]
    d = v.loc["max-loss(mix50) - min(max-loss(none), max-loss(corr))"]
    s = (f"max |coverage error| {worst:.4f}; max-loss none {v.loc['max-over-pi loss none', 'value']:.3f}, corr {v.loc['max-over-pi loss corr', 'value']:.3f}, "
         f"mix {v.loc['max-over-pi loss mix50', 'value']:.3f}; difference {d['value']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]")
    return s, ("PASS" if worst <= COV_TOL and d["value"] < 0 else "FAIL")


ROWS = [("H1, clause 1 (detectability)", v_h1_detect), ("H1, tenfold clause", v_h1_tenfold), ("H1, area clause", v_h1_area),
        ("H2, accuracy", v_h2_acc), ("H2, accuracy", v_h2_acc_cnn), ("H2, comparative", v_h2_comp), ("H2, unpaired", v_h2_unpaired),
        ("H2, flag", v_h2_flag), ("H2, flag", v_h2_flag_cnn),
        ("Remedy: template-corrected bias removal", v_resid), ("Remedy: harm/gain symmetry", v_pstar), ("Remedy: widen", v_widen),
        ("Remedy: equal-weight mixture (p = 0.5)", v_mix)]


def verdict_table(tables):
    out = []
    for label, fn in ROWS:
        try:
            s, v = fn(tables)
        except KeyError as e:
            s, v = f"table missing: {e}", "UNDEFINED"
        except Exception as e:                                         # noqa: BLE001  shown, never hidden
            s, v = f"{type(e).__name__}: {e}", "ERROR"
        out.append(dict(row=label, check=fn.__name__, statistic=s, verdict=v))
    return pd.DataFrame(out)


def heldout_tables(suffix="", root=ROOT / "results"):
    import run_m7_partB as P
    t, nf = {}, {}
    for name, fn in (("h1", lambda: h1_tables("wp1_ho" + suffix, "wp1c_ho" + suffix, _heldout_profiles(suffix, root), root)),
                     ("h2", lambda: h2_tables("wp2inf_ho" + suffix, root)), ("cnn", lambda: cnn_tables(P.CNN_EXPERIMENT + suffix, root=root)),
                     ("remedy", lambda: remedy_tables("m7dev_ho" + suffix, root))):
        try:
            t.update(fn())
        except (ValueError, FileNotFoundError, KeyError) as e:          # a step that was not run: its rows are UNDEFINED
            nf[name] = f"not available: {type(e).__name__}: {e}"
    return t, nf


def _heldout_profiles(suffix, root):
    import json
    runs = sorted((root / ("m7partB" + suffix)).glob("*/meta.json"))
    if not runs:
        raise FileNotFoundError("no Part B run")
    return json.loads(runs[-1].read_text())["profiles"]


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
        print("\nnon-finite values in the dev tables:", {k: nonfinite(v) for k, v in dev_tables().items()})
        return dev
    held, missing = heldout_tables(a.suffix)
    ho = verdict_table(held)
    both = dev[["row", "check", "verdict", "statistic"]].rename(columns={"verdict": "dev_verdict", "statistic": "dev_value"})
    both["heldout_verdict"], both["heldout_value"] = ho.verdict.to_numpy(), ho.statistic.to_numpy()
    print("\nVERDICTS: dev | held-out")
    for _, r in both.iterrows():
        print(f"  {r.row:42s} dev: {r.dev_verdict:32s} held-out: {r.heldout_verdict}\n      dev value:      {r.dev_value}\n      held-out value: {r.heldout_value}")
    print("\nnon-finite values in the held-out tables:", {k: nonfinite(v) if isinstance(v, pd.DataFrame) else v for k, v in held.items()})
    if missing:
        print("steps without results:", missing)
    return both


if __name__ == "__main__":
    main()
