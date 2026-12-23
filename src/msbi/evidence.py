"""Evidence tables for H1 / DP1 from the WP1 runs (M2): gamma^2 and gamma^2_M against the 130 / 280 requirements,
and the two H1 clauses. Reads the thresholds from configs/thresholds.yaml; never touches the sealed held-out files."""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from msbi import geometry, io

ROOT = Path(__file__).resolve().parents[2]
BARYON_LIKE = ["S1", "S2", "S3", "S4", "S5"]
GAMMA2 = geometry.METRICS.index("gamma2")


def thresholds():
    t = yaml.safe_load((ROOT / "configs" / "thresholds.yaml").read_text())
    return t["gamma2_req"]["beta_0.5"], t["gamma2_req"]["beta_0.9"]


def load_wp1(root=ROOT / "results"):
    """Concatenated result table and the bootstrap replicates {(field, N): {summary: (B, n_profiles, n_metrics)}}."""
    tabs, boots, profiles = [], {}, None
    for d in io.list_runs(root, "wp1"):
        r = io.load_run(d)
        tabs.append(r.table)
        profiles = r.config["profiles"]
        boots[(r.config["field"], r.config["N"])] = {k[5:]: v for k, v in r.arrays.items() if k.startswith("boot_")}
    return pd.concat(tabs, ignore_index=True), boots, profiles


def dp1_table(df):
    """One row per (field, summary, N): the baryon-like profile with the largest gamma^2 and the one with the largest
    gamma^2_M, with 95% bootstrap intervals, and where they sit relative to the 130 and 280 requirements."""
    req130, req280 = thresholds()
    rows = []
    for (f, summ, N), g in df[df.profile.isin(BARYON_LIKE)].groupby(["field", "summary", "N"]):
        a, m = g.loc[g.gamma2.idxmax()], g.loc[g.gamma2_M.idxmax()]
        rows.append(dict(field=f, summary=summ, N=N, profile=a.profile, gamma2=a.gamma2, gamma2_lo=a.gamma2_lo, gamma2_hi=a.gamma2_hi,
                         profile_M=m.profile, gamma2_M=m.gamma2_M, gamma2_M_lo=m.gamma2_M_lo, gamma2_M_hi=m.gamma2_M_hi,
                         hi_over_130=a.gamma2_hi / req130, reaches_130=bool(a.gamma2 >= req130), reaches_280=bool(a.gamma2 >= req280)))
    return pd.DataFrame(rows)


def _ci(x):
    x = x[np.isfinite(x)]
    return tuple(np.percentile(x, [2.5, 97.5])) if len(x) else (np.nan, np.nan)


def hos_over_ps(df, boots, profiles, field="lognormal"):
    """gamma^2(summary) / gamma^2(PS) per baryon-like profile and area, with paired bootstrap intervals (H1, clause 2)."""
    rows = []
    for (f, N), b in boots.items():
        if f != field:
            continue
        for summ in ("peaks", "l1"):
            for p in BARYON_LIKE:
                i = profiles.index(p)
                num, den = b[summ][:, i, GAMMA2], b["ps"][:, i, GAMMA2]
                g = df[(df.field == f) & (df.N == N) & (df.profile == p)].set_index("summary").gamma2
                lo, hi = _ci(num / den)
                rows.append(dict(field=f, N=N, profile=p, summary=summ, ratio=g[summ] / g["ps"], ratio_lo=lo, ratio_hi=hi))
    return pd.DataFrame(rows)


def area_dependence(df, boots, profiles, field, summary="ps"):
    """max_N gamma^2 / min_N gamma^2 per baryon-like profile (H1 falsifies if this exceeds 2 for lognormal PS); the
    interval pairs replicate r of every area (areas use independent seeds, so any pairing is valid)."""
    Ns = sorted(N for (f, N) in boots if f == field)
    rows = []
    for p in BARYON_LIKE:
        i = profiles.index(p)
        rep = np.stack([boots[(field, N)][summary][:, i, GAMMA2] for N in Ns], axis=1)
        pt = np.array([df[(df.field == field) & (df.N == N) & (df.summary == summary) & (df.profile == p)].gamma2.iloc[0] for N in Ns])
        lo, hi = _ci(rep.max(1) / rep.min(1))
        rows.append(dict(field=field, summary=summary, profile=p, ratio=pt.max() / pt.min(), ratio_lo=lo, ratio_hi=hi,
                         argmax_N=Ns[int(pt.argmax())], argmin_N=Ns[int(pt.argmin())]))
    return pd.DataFrame(rows)
