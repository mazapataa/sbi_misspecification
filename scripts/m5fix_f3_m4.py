"""F3 (m5-fix): median relative error of the paired M4 cases of lognormal N = 64, per summary: the committed 3-seed ensembles (wp2inf),
the old seed-0 NPE alone on the pre-fix simulator (control), and the new seed-0 NPE on normalized maps. 95% bootstrap intervals over cases.
Criterion (pre-registered 28 Dec 2026): posterior s.d. changes < 5% AND new errors stay inside the committed bootstrap intervals.
Writes results/summary/m5fix_f3_m4_median_error.csv (+ the matched-case table)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from msbi import wp2

SETS = {"committed 3-seed (pre-fix)": "wp2inf", "old seed0 (pre-fix, control)": "m5fix_inf_legacy", "new seed0 (normalized)": "m5fix_inf"}
rows, sig = [], []
tabs = {}
for lab, exp in SETS.items():
    for summ in ("ps", "l1"):
        t, _ = wp2.load_m4(ROOT / "results", exp, "paired", where=lambda c, s=summ: c["field"] == "lognormal" and c["N"] == 64 and c["summary"] == s)
        tabs[(lab, summ)] = t
        e = wp2.median_error_table(t).assign(set=lab, summary=summ)
        rows.append(e)
        inc = t[t.included].drop_duplicates(wp2.CASE)
        sig.append(dict(set=lab, summary=summ, cases=len(t.drop_duplicates(wp2.CASE)), included=len(inc), sigma_lnA_mean=t.drop_duplicates("theta0_idx").sigma_lnA.mean(),
                        sigma_n_mean=t.drop_duplicates("theta0_idx").sigma_n.mean()))
out = pd.concat(rows)
out.round(4).to_csv(ROOT / "results/summary/m5fix_f3_m4_median_error.csv", index=False)
print(pd.DataFrame(sig).round(4).to_string())
for subset in ("band", "overall"):
    for summ in ("ps", "l1"):
        print(f"\n== {subset}, {summ}: median rel. error [95% CI]")
        p = out[(out.subset == subset) & (out.summary == summ)]
        for K in (1, 5, 25):
            for m in ("direct", "fisher", "infl_b", "infl_a"):
                cell = [f"{r['median']:.4f} [{r.lo:.4f},{r.hi:.4f}] n={r.n_cases}" for _, r in
                        ((p[(p.set == s) & (p.method == m) & (p.K == K)].iloc[0]) for s in SETS).__iter__() if False] if False else None
                s = []
                for lab in SETS:
                    r = p[(p.set == lab) & (p.method == m) & (p.K == K)].iloc[0]
                    s.append(f"{r['median']:.4f} [{r.lo:.4f},{r.hi:.4f}] n={int(r.n_cases)}")
                new, com = p[(p.set == "new seed0 (normalized)") & (p.method == m) & (p.K == K)].iloc[0], p[(p.set == "committed 3-seed (pre-fix)") & (p.method == m) & (p.K == K)].iloc[0]
                inside = com.lo <= new["median"] <= com.hi
                print(f"K={K:2d} {m:7s} | committed {s[0]} | old-s0 {s[1]} | new-s0 {s[2]} | new inside committed CI: {inside}")
