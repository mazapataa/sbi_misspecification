import os
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[v]="1"
"""DP1 power check: why the Gaussian N = 64 Mahalanobis-PS cells sit at 0.028-0.034 and 0.072 (report only; the DP1 verdict is unchanged).
Checks that the null critical value and the power run use one C, and splits the statistic into mean-shift and covariance-change parts.
Writes results/summary/wp1_power_cells_diagnostic.csv."""
import numpy as np, pandas as pd, yaml
from msbi import evidence, geometry, io, simulate, spectra
cfg=yaml.safe_load(open("configs/wp1_lognormal.yaml")); N=64; field="gaussian"
run=[r for r in (io.load_run(d) for d in io.list_runs("results","wp1")) if (r.config["field"],r.config["N"])==(field,N)][0]
null=[r for r in (io.load_run(d) for d in io.list_runs("results","gofnull")) if (r.config["base_experiment"],r.config["field"],r.config["N"])==("wp1",field,N)][0]
at={n:i for i,n in enumerate(run.meta["settings"])}; a=run.arrays["ps"]; h=np.array(cfg["h"])
pm=np.stack([np.stack([a[at[f"p{i}-"]],a[at[f"p{i}+"]]]) for i in range(2)]); keep,J,Ci=geometry._prepare(a[at["fid"]],pm,h,np.arange(a.shape[1]))
Q=evidence.gls_quadratic_form(J,Ci); mu0=a[at["fid"]].mean(0)[keep]
Tn=evidence.gls_statistic(null.arrays["null_ps"][:,keep],mu0,Q); crit=np.quantile(Tn,.95)
Cfid=np.cov(a[at["fid"]][:,keep],rowvar=False); Cnull=np.cov(null.arrays["null_ps"][:,keep],rowvar=False)
print(f"C used for Q (2,000 fiducial sims, Hartlap) vs the 20,000 null replicates: trace ratio {np.trace(Cfid)/np.trace(Cnull):.4f}; the null critical value and the power run both use this Q and mu0 (one prep)")
print(f"null T: mean {Tn.mean():.2f} (dof {keep.sum()-2}), crit95 {crit:.2f}")
modes=spectra.lattice(N,N*cfg["pixel"],cfg["kmax"]).modes()
rows=[]
for p in ("S1","S2","S3","S5"):
    m=evidence.amplitude_for_bias(p,modes,0.3,L=N*cfg["pixel"],kmax=cfg["kmax"])
    sim=simulate.run_cell(field,N,dict(cfg,amplitude=m),1,[("alt",tuple(spectra.TH0),p)],n_sims=2000,seed_tag=6)["arrays"]["ps"][0][:,keep]
    Ta=evidence.gls_statistic(sim,mu0,Q); Ca=np.cov(sim,rowvar=False)
    rows.append(dict(profile=p,amplitude=m,rate=np.mean(Ta>crit),mean_T_alt_over_null=Ta.mean()/Tn.mean(),trace_C_alt_over_null=np.trace(Ca)/np.trace(Cnull),mean_shift_part=float((sim.mean(0)-mu0)@Q@(sim.mean(0)-mu0)),dof=int(keep.sum()-2)))
    print(f"{p}: amplitude {m:.2f}  rate {np.mean(Ta>crit):.3f}  mean T alt/null {Ta.mean()/Tn.mean():.3f}  trace C alt/null {np.trace(Ca)/np.trace(Cnull):.3f}  "
          f"mean-shift part (|Q^1/2 Delta|^2) {float((sim.mean(0)-mu0)@Q@(sim.mean(0)-mu0)):.3f}")

pd.DataFrame(rows).round(4).to_csv("results/summary/wp1_power_cells_diagnostic.csv",index=False)
