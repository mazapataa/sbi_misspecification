"""M7b stage 4, item 0: EXPLORATORY (opened held-out family; post hoc; read-only on the saved m7dev_ho runs). No verdict changes.

In the M7 Part B remedy row "template-corrected bias removal" (m7_partB_verdicts.remedy_tables -> v_resid), in table h and in m7b (a),
groups are keyed (cell, theta0_idx, profile, amp). The pixel families (pixel_window, sparse_artifacts) have no amplitude: their five
m copies are the same observations corrected with independent templates (run_m7_partB.py docstring), and dedupe_amplitude_free is
applied only to the H1/H2/CNN tables. So each pixel condition (cell, theta0) counts five times in the pooled residual.
This script recomputes the pooled residual (verdict population: included at 3 sigma, uncorrected bias >= 0.5 sigma) with the copies
collapsed to one group per (cell, theta0, profile), two ways: (i) keep m = 1.0 (the dedupe rule of the H1/H2/CNN tables); (ii) the mean of
the five copies' group norms. Also per profile x stratum for ref = post and ref = true (table h), and per profile x summary x field (m7b a).
Also (added 31 Dec 2026) the p* row (groups (cell, profile, m) with gain >= 0.3 at K = 5, inside [0.4, 0.6]) and the p = 0.5 mixture row
(max |coverage error| over pi and level, max-over-pi losses) with the pixel copies collapsed to m = 1.0, using the confirmatory definitions
copied in m7_partB_diagnostics (pstar_summary, mix_stats).

    python scripts/diagnostics/m7b_s4_collapse_copies.py  ->  results/summary/m7b_s4_0_collapsed.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "diagnostics"))
import m7_partB_diagnostics as D  # noqa: E402
import m7_partB_diagnostics_gh as GH  # noqa: E402

LABEL = "EXPLORATORY (opened held-out family; post hoc; copies collapsed)"
PIX = ("pixel_window", "sparse_artifacts")


def main():
    t = D.load_m7()
    post, true = GH.group_norms(t, "post"), GH.group_norms(t, "true")
    key = ["cell", "theta0_idx", "profile", "amp"]
    G = post.merge(true[key + ["corr_norm"]].rename(columns={"corr_norm": "corr_true"}), on=key)
    _, fl = D.group_bias(t)
    floor = float(np.median(fl))
    full = G[G.none_norm >= 0.5]
    assert len(full) == 546 and np.isclose(full.corr_norm.median(), 0.2783, atol=5e-5)
    pix = G.profile.isin(PIX)
    variants = {
        "as registered (copies per amplitude)": G,
        "collapsed: m = 1.0 only": pd.concat([G[~pix], G[pix & (G.amp == 1.0)]], ignore_index=True),
        "collapsed: mean of copies": pd.concat([G[~pix], G[pix].groupby(["cell", "theta0_idx", "profile"], as_index=False)[["none_norm", "corr_norm", "corr_true"]].mean().assign(amp=np.nan)],
                                               ignore_index=True),
    }
    rows = []
    for name, V in variants.items():
        V = V[V.none_norm >= 0.5].copy()
        V["stratum"] = V.none_norm.map(GH.stratum)
        V["field"], V["N"], V["summary"] = zip(*V.cell.str.split(":"))
        rows.append(dict(label=LABEL, variant=name, table="v_resid", profile="all", summary="all", field="all", stratum="all", n_groups=len(V),
                         residual_post=V.corr_norm.median(), residual_true=V.corr_true.median(), floor=floor,
                         margin_post=V.corr_norm.median() - floor, rule_pass_post=bool(V.corr_norm.median() <= floor + 0.05)))
        for p in D.PROFILES:
            for st in [GH.SNAME[s] for s in GH.STRATA] + ["all"]:
                q = V[(V.profile == p) & ((V.stratum == st) | (st == "all"))]
                if len(q):
                    rows.append(dict(label=LABEL, variant=name, table="h", profile=p, summary="all", field="all", stratum=st, n_groups=len(q),
                                     residual_post=q.corr_norm.median(), residual_true=q.corr_true.median(), floor=floor))
            for s_ in ("ps", "l1"):
                for f in ("gaussian", "lognormal"):
                    q = V[(V.profile == p) & (V.summary == s_) & (V.field == f)]
                    if len(q):
                        rows.append(dict(label=LABEL, variant=name, table="m7b_a", profile=p, summary=s_, field=f, stratum="all", n_groups=len(q),
                                         residual_post=q.corr_norm.median(), residual_true=q.corr_true.median(), floor=floor))
    # p* and mixture rows: as registered and collapsed (pixel profiles: m = 1.0 only)
    import make_m7_summary as M
    ps, mix = M.pstar_tables(t), D.load_mix()
    for name, keep in (("as registered (copies per amplitude)", lambda df: df),
                       ("collapsed: m = 1.0 only", lambda df: df[~df.profile.isin(PIX) | (df.amp == 1.0)])):
        q = D.pstar_summary(keep(ps))
        rows.append(dict(label=LABEL, variant=name, table="pstar", profile="all", summary="all", field="all", stratum="all", n_groups=q["n_groups"],
                         pstar_inside=q["n_inside"], pstar_min=q["pstar_min"], pstar_median=q["pstar_median"], pstar_max=q["pstar_max"], rule_pass=q["pass_rule"]))
        m_ = D.mix_stats(keep(mix))
        rows.append(dict(label=LABEL, variant=name, table="mix50", profile="all", summary="all", field="all", stratum="all", n_groups=int(len(keep(mix))),
                         mix_max_abs_cov_err=m_["max |coverage error|"], mix_loss_none=m_["max-over-pi loss none"], mix_loss_corr=m_["max-over-pi loss corr"],
                         mix_loss_mix50=m_["max-over-pi loss mix50"], mix_difference=m_["difference"], rule_pass=m_["pass_rule"]))
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "summary" / "m7b_s4_0_collapsed.csv", index=False)
    pd.set_option("display.width", 250, "display.max_rows", 300)
    print(out[out.table == "v_resid"].drop(columns=["label", "table", "profile", "summary", "field", "stratum"]).round(4).to_string(index=False))
    h = out[(out.table == "h") & (out.stratum == "all")].pivot(index="profile", columns="variant", values=["n_groups", "residual_post", "residual_true"])
    print(h.round(3).to_string())
    print(out[out.table.isin(["pstar", "mix50"])].dropna(axis=1, how="all").drop(columns=["label", "profile", "summary", "field", "stratum"]).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
