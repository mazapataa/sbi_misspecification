"""Pre-registered M4 rule: a case enters M4 only if theta_dagger +- 4 posterior s.d. lies inside the prior.

Exact pseudo-true shifts on the fixed-pixel lattice (per-mode Whittle, independent of theta0), posterior s.d. from the linearised
geometry of each summary (WP1 runs, physical scan). Counts violations for the training prior and the 5 theta0 draws, and for the
worst corners of the theta0 box. Writes results/summary/m4_prior_rule.csv.
"""
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from msbi import discrepancy, geometry, io, spectra

ROOT = Path(__file__).resolve().parents[1]
PROFILES, AMPS, AREAS = ["S1", "S2", "S3", "S4", "S5", "T1", "O1"], discrepancy.AMPLITUDE_MULTIPLIERS, (64, 128)
TH0_BOX = (np.array([-0.3, 1.7]), np.array([0.3, 2.3]))
PRIORS = {"old (+-0.5)": (np.array([-0.5, 1.5]), np.array([0.5, 2.5])), "wide": (np.array([-1.0, 1.0]), np.array([1.0, 3.0]))}


def shifts():
    rows = []
    for N in AREAS:
        L = N * spectra.PIXEL
        modes = spectra.lattice(N, L).modes()
        for p in PROFILES:
            for m in AMPS:
                prof = discrepancy.make_o1(L, 5.0, "S5", m, bins=modes) if p == "O1" else discrepancy.get(p, m)
                d = geometry.analyze(prof, modes)
                rows.append(dict(N=N, profile=p, amp=m, dlnA=d.dtheta[0], dn=d.dtheta[1], b_max=np.abs(d.b_exact).max()))
    return pd.DataFrame(rows)


def posterior_sd():
    out = {}
    for d in io.list_runs(ROOT / "results", "wp1"):
        r = io.load_run(d)
        c = r.config
        if c["N"] not in AREAS:
            continue
        at = {n: i for i, n in enumerate(r.meta["settings"])}
        for s in ("ps", "l1"):
            a = r.arrays[s]
            pm = np.stack([np.stack([a[at[f"p{i}-"]], a[at[f"p{i}+"]]]) for i in range(2)])
            keep, J, Ci = geometry._prepare(np.log(a[at["fid"]]), np.log(pm), np.array(c["h"]), np.arange(a.shape[1]))
            out[(c["field"], c["N"], s)] = np.sqrt(np.diag(np.linalg.inv(J.T @ Ci @ J)))
    return out


def main():
    sh, sd = shifts(), posterior_sd()
    print("exact pseudo-true shifts on the lattice (max over profiles, by amplitude multiplier):")
    print(sh.groupby(["N", "amp"])[["dlnA", "dn"]].agg(lambda x: x.abs().max()).round(3).to_string())
    top = sh.loc[[sh.dlnA.abs().idxmax(), sh.dn.abs().idxmax()]]
    print("largest |dlnA|, |dn|:", top[["N", "profile", "amp", "dlnA", "dn"]].round(3).to_dict("records"))
    th0 = np.random.default_rng(20261226).uniform(*TH0_BOX, (5, 2))
    corners = np.array(list(itertools.product(*zip(*TH0_BOX))))
    rows = []
    for (field, N, s), sig in sd.items():
        for name, (lo, hi) in PRIORS.items():
            for lab, pts in (("5 draws", th0), ("worst corners", corners)):
                bad = tot = 0
                for _, c in sh[sh.N == N].iterrows():
                    for t0 in pts:
                        tdag = t0 + np.array([c.dlnA, c.dn])
                        bad += not (np.all(tdag - 4 * sig >= lo) and np.all(tdag + 4 * sig <= hi)); tot += 1
                rows.append(dict(field=field, N=N, summary=s, prior=name, theta0=lab, sd_lnA=sig[0], sd_n=sig[1], violations=bad, cases=tot))
    df = pd.DataFrame(rows)
    df.round(4).to_csv(ROOT / "results" / "summary" / "m4_prior_rule.csv", index=False)
    print("\ntheta0 draws:", th0.round(3).tolist())
    print(df.pivot_table(index=["field", "N", "summary"], columns=["prior", "theta0"], values="violations", aggfunc="sum").to_string())
    print("\ncases per cell:", 35 * 5, "(5 draws) /", 35 * 4, "(corners); sd (lnA, n):")
    print(df.drop_duplicates(["field", "N", "summary"])[["field", "N", "summary", "sd_lnA", "sd_n"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
