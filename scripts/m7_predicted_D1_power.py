"""M7 section 1b (pre-registered prediction): expected power of the field GoF check for each D1 profile and amplitude, from the committed
WP1 geometry on the normalized simulator (results/summary/wp1_geometry_all.csv): lambda(m) = m^2 lambda(1) (first order; gamma^2 = lambda / b^2
does not depend on m), b(m) = m b(1), and
power = P(noncentral chi2(d_eff - 2, f * lambda(m)) > chi2_{0.95}(d_eff - 2)) with f = lambda_0.5(chi2) / lambda_0.5(MC) from the Monte Carlo lambda_beta table
(results/summary/wp1_dp1_mc.csv: req130_chi2 / req130_mc, same cell), so that the Monte Carlo null's departure from chi^2 enters through the power-0.5 requirement and
power = alpha at lambda = 0. T1 has lambda = 0 (pure tilt, absorbed by construction):
power = alpha. INFERRED approximation: the covariance change under the alternative is ignored (CLAUDE.md sec. 3e: the true power can be lower).
Also prints the amplitude at which the O1 profile (the D3 analogue) reaches power 0.5. Writes results/summary/m7_predicted_D1_power.csv."""
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats, optimize

ROOT = Path(__file__).resolve().parents[1]
g = pd.read_csv(ROOT / "results/summary/wp1_geometry_all.csv")
mc = pd.read_csv(ROOT / "results/summary/wp1_dp1_mc.csv")
AMPS = (0.25, 0.5, 1.0, 1.5, 2.0)
rows, o1 = [], []
for field in ("gaussian", "lognormal"):
    for N in (64, 128):
        for s in ("ps", "l1"):
            m_ = mc[(mc.field == field) & (mc.N == N) & (mc.summary == s)].iloc[0]
            f = float(m_.req130_chi2 / m_.req130_mc)
            for p in ("S1", "S2", "S3", "S4", "T1", "O1"):
                r = g[(g.field == field) & (g.N == N) & (g.summary == s) & (g.profile == p)].iloc[0]
                dof, lam1, b1 = int(r.d_eff) - 2, float(r.lam), max(abs(r.b_lnA), abs(r.b_n))
                lam1 = 0.0 if p == "T1" else lam1
                power = lambda m: float(stats.ncx2.sf(stats.chi2.ppf(0.95, dof), dof, f * lam1 * m * m)) if lam1 > 0 else 0.05
                if p == "O1":
                    m50 = optimize.brentq(lambda m: power(m) - 0.5, 1e-3, 1e4)
                    o1.append(dict(field=field, N=N, summary=s, lam_at_1=lam1, amplitude_for_power_0p5=m50))
                    continue
                for m in AMPS:
                    rows.append(dict(field=field, N=N, summary=s, profile=p, amplitude=m, max_abs_b_sigma=b1 * m, lam=lam1 * m * m, gamma2=float(r.gamma2),
                                     dof=dof, f_mc=f, expected_power=power(m)))
df = pd.DataFrame(rows)
df.round(5).to_csv(ROOT / "results/summary/m7_predicted_D1_power.csv", index=False)
pd.DataFrame(o1).round(3).to_csv(ROOT / "results/summary/m7_predicted_O1_amplitude.csv", index=False)
pd.set_option("display.width", 200)
for (f, N, s), d in df.groupby(["field", "N", "summary"]):
    print(f"\n{f} N={N} {s}: expected power (alpha = 0.05); max|b| in sigma at amplitude 1 in brackets")
    t = d.pivot(index="profile", columns="amplitude", values="expected_power").round(3)
    t["b(1)"] = d[d.amplitude == 1].set_index("profile").max_abs_b_sigma.round(2)
    print(t.to_string())
print("\nO1 (D3 analogue): amplitude multiplier for power 0.5"); print(pd.DataFrame(o1).round(2).to_string(index=False))
print("\nmax expected power over all D1 cells:", round(df[df.profile != "T1"].expected_power.max(), 3))
