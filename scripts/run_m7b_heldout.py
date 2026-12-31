"""M7b held-out driver (CLAUDE.md sec. 3m). Two phases, run separately, with a commit in between:

  --phase 1  after the seal check: per unit (operator x strength x summary x field x N), sigma and D at the five M7 theta0 (stage-1 D
             function, K = 100 paired runs, step 1 sigma), D_max, class (low <= 0.03, high >= 0.1, middle otherwise), the uncorrected
             posterior of the D1 observations, inclusion at 3 sigma, the population (bias in [0.5, 10] sigma), the unit median bias and
             P = D_max^5 x unit median bias. Writes results/summary/m7b_<set>_phase1.csv. No corrected posterior, no residual.
  --phase 2  refuses unless that CSV is tracked by git and unchanged since the last commit. One-step, iterated (K = 5, T = 5, stop at
             0.1 sigma, one template seed per group across iterations; non-converged rows keep the last iterate), oracle (diagnostic),
             equal-weight mixture with the iterated template; claims C1-C6 with a cluster bootstrap (90%) over (unit, theta0, realization);
             writes results/summary/m7b_<set>_phase2_{claims,units,above10}.csv.

  --set heldout   parses configs/m7b_heldout.yaml only if its SHA-256 equals configs/m7b_heldout.sha256 AND sec. 3m of CLAUDE.md contains a
                  line beginning with "**M7b sealed file opened" (the opening line). Otherwise SealError, before any parse.
  --set dev       dry run on the stage-2 DEV operators of configs/m7b_dev.yaml (Kb, Ks, Pc, Pt); a code check, labelled dev.

Observations, sigma, seeds and inclusion follow stage 2 (scripts/m7b_s2c_iter_dev.py): five M7 theta0, 40 realizations (tag 1000 + theta0
index, the same for every operator), matched A1 copies (base simulator, same seeds), the M7 NPE ensembles projected onto the box (M7 Part A
convention; no rejection sampling, so the Part B zero-acceptance and 1e-4 rules cannot trigger: a unit with non-finite output is isolated,
counted and left out of the claims). Group g of a job uses template tag <template_tag> + g with g = 5 * (unit index in the job's full unit
list) + theta0 index + 1, so a unit's templates do not depend on which other units are run. The projected (leaked) posterior mass is
recorded per observation for the uncorrected and the iterated-template posterior.

    python scripts/run_m7b_heldout.py --set dev --phase 1 [--processes 4]
    git add results/summary/m7b_dev_phase1.csv && git commit ...
    python scripts/run_m7b_heldout.py --set dev --phase 2 [--processes 4] [--B 1000]
"""
import os
import sys

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "2")

import argparse
import hashlib
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from msbi import m7, m7b, simulate  # noqa: E402

HO_REL, SEAL_REL = "configs/m7b_heldout.yaml", "configs/m7b_heldout.sha256"
OPENING_PREFIX = "**M7b sealed file opened"
SUMMARIES = ("ps", "l1")
PIS = (0.0, 0.25, 0.5, 0.75, 1.0)
LABEL = {"dev": "dev (dry run of the M7b held-out driver; code check)", "heldout": "M7b confirmatory (held-out)"}
D_LOW, D_HIGH, BIAS_LO, BIAS_HI, P_MAX, MARGIN, MIX_MAX = 0.03, 0.1, 0.5, 10.0, 0.1, 0.05, 0.03
K_TEMPLATE, T_ITER, TOL = 5, 5, 0.1


class SealError(RuntimeError):
    pass


class CommitError(RuntimeError):
    pass


# ------------------------------------------------------------------------------------------------------------------------------
# seal and commit gates
# ------------------------------------------------------------------------------------------------------------------------------
def section_3m(text):
    lines, out, on = text.splitlines(), [], False
    for ln in lines:
        if ln.startswith("## "):
            on = ln.startswith("## 3m")
            continue
        if on:
            out.append(ln)
    return out


def opening_line(root=ROOT):
    for ln in section_3m((Path(root) / "CLAUDE.md").read_text()):
        if ln.startswith(OPENING_PREFIX):
            return ln
    return None


def check_seal(root=ROOT):
    """SealError unless the sealed file's hash matches the recorded one and sec. 3m has an opening line. Returns the digest. Never parses."""
    root = Path(root)
    rec = {}
    for ln in (root / SEAL_REL).read_text().splitlines():
        if ln.strip():
            h, p = ln.split()
            rec[p] = h
    if HO_REL not in rec:
        raise SealError(f"{SEAL_REL} has no entry for {HO_REL}")
    h = hashlib.sha256((root / HO_REL).read_bytes()).hexdigest()
    if h != rec[HO_REL]:
        raise SealError(f"{HO_REL}: sha256 {h} != recorded {rec[HO_REL]}")
    if opening_line(root) is None:
        raise SealError(f"no opening line ('{OPENING_PREFIX} ...') in sec. 3m of CLAUDE.md: the sealed file stays closed")
    return h


def load_heldout(root=ROOT):
    check_seal(root)
    spec = yaml.safe_load((Path(root) / HO_REL).read_text())
    if spec.get("schema") != "m7b_heldout_v1":
        raise SealError("unexpected schema")
    return spec


def require_committed(path, repo=ROOT):
    """CommitError unless `path` is tracked by git and identical to HEAD (no staged or unstaged change)."""
    path, repo = Path(path), Path(repo)
    rel = str(path.resolve().relative_to(repo.resolve()))
    if subprocess.run(["git", "-C", str(repo), "ls-files", "--error-unmatch", rel], capture_output=True).returncode != 0:
        raise CommitError(f"{rel} is not committed: commit the phase-1 classification before phase 2")
    if subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--", rel], capture_output=True, text=True).stdout.strip():
        raise CommitError(f"{rel} differs from the committed version")
    return subprocess.run(["git", "-C", str(repo), "log", "-1", "--format=%h", "--", rel], capture_output=True, text=True).stdout.strip()


# ------------------------------------------------------------------------------------------------------------------------------
# operator sets
# ------------------------------------------------------------------------------------------------------------------------------
def configs(set_, root=ROOT):
    c2 = yaml.safe_load((Path(root) / "configs" / "m7b_dev.yaml").read_text())
    c1 = yaml.safe_load((Path(root) / c2["base_config"]).read_text())
    if set_ == "dev":
        ops = {k: dict(domain=v["domain"], strengths=v["strengths"]) for k, v in c2["profiles"].items()}
        return c1, c2, ops, c2["remedy"]["tag_template"]
    spec = load_heldout(root)
    return c1, c2, spec["operators"], spec["template_tag"]


def unit_list(ops):
    return [dict(operator=o, domain=v["domain"], strength=float(a)) for o, v in ops.items() for a in v["strengths"]]


def make_profile(set_, op, spec, strength, field, N, c1, c2):
    """(profile argument for msbi.m7b.summaries_all, c_ref)."""
    if set_ == "dev":
        cref = None
        if op == "Pt":
            pc = c2["pt_cref"]
            cref = float(m7b.final_maps(field, N, c1, np.tile(pc["theta"], (pc["n_maps"], 1)), pc["tag"]).std(axis=(-2, -1)).mean())
        return (op, strength), cref
    t = spec["type"]
    if t == "dlnP_tanh":
        f = lambda k, th: m7b.dlnP_tanh(k, th, strength, spec["k0"], spec["width"])
    elif t == "dlnP_gauss_lnk":
        f = lambda k, th: m7b.dlnP_gauss_lnk(k, th, strength, spec["kc0"], spec["width"], spec["beta_n"], spec["n0"])
    elif t == "binomial_smooth":
        f = lambda m: m7b.binomial_smooth(m, strength)
    elif t == "bright_mask":
        u = float(spec["mu0"][field][N]) + strength * float(spec["sigma0"][field][N])
        f = lambda m: m7b.bright_mask(m, u)
    else:
        raise SealError(f"unknown operator type {t}")
    return (m7b.Operator(op, spec["domain"], f), 1.0), None


def sims(field, N, c1, thetas, tag, prof, cref, spec, summary):
    p, a = prof if prof is not None else (None, 1.0)
    return m7b.summaries_all(field, N, c1, thetas, tag, p, a, spec=spec, c_ref=cref, names=(summary,))[summary]


def template(field, N, c1, th_ref, tag, prof, cref, spec, summary):
    p, a = prof
    return m7b.paired_template_all(field, N, c1, th_ref, tag, p, a, K_TEMPLATE, spec=spec, c_ref=cref, names=(summary,))[summary]


def draw_proj(raw_ens, x, S, seed, lo, hi):
    """Projected samples (as m7.draw on the projecting BoxEnsemble: same raw draws, then clipped) and the leaked fraction per row."""
    s = m7.draw(raw_ens, x, S, seed)
    lo_t, hi_t = torch.as_tensor(lo, dtype=torch.float32), torch.as_tensor(hi, dtype=torch.float32)
    leak = ((s < lo_t) | (s > hi_t)).any(-1).float().mean(0).numpy()
    return torch.maximum(torch.minimum(s, hi_t), lo_t), leak


# ------------------------------------------------------------------------------------------------------------------------------
# the job: one (field, N, summary) with its units; phase 1 stops before any corrected posterior
# ------------------------------------------------------------------------------------------------------------------------------
def job(args):
    set_, phase, field, N, summary, only = args
    torch.set_num_threads(2)
    import run_m7_dev as RD
    t0 = time.time()
    c1, c2, ops, tag0 = configs(set_)
    rc, Dc, bc = c2["remedy"], c2["D"], c2["bias"]
    lo, hi = np.array(c1["prior"]["lo"], float), np.array(c1["prior"]["hi"], float)
    spec = simulate.make_spec(N, c1)
    ens = RD.load_ensemble(c1["base_npe_experiment"], field, N, summary, c1["prior"]["lo"], c1["prior"]["hi"])
    raw = m7.BoxEnsemble(ens, lo, hi, project=False)
    th0 = np.random.default_rng(c1["theta0_seed"]).uniform(c1["theta0_box"]["lo"], c1["theta0_box"]["hi"], (c1["n_theta0"], 2))
    R, S = bc["n_real"], c1["S"]
    U = unit_list(ops)
    sel = [i for i, u in enumerate(U) if only is None or (u["operator"], u["strength"]) in only]
    profs = {i: make_profile(set_, U[i]["operator"], ops[U[i]["operator"]], U[i]["strength"], field, N, c1, c2) for i in sel}
    sig = {}
    for t in range(len(th0)):
        xm = sims(field, N, c1, np.tile(th0[t], (Dc["n_sigma"], 1)), Dc["tags"]["sigma"], None, None, spec, summary)
        sig[t] = m7.posterior_sd(raw, xm.mean(0, keepdims=True), 2000, 17)[0].astype(float)
    # observations: D1 blocks (theta0 outer, unit inner), then the matched A1 copies in the same order
    blocks = []
    xa = {t: sims(field, N, c1, np.tile(th0[t], (R, 1)), bc["tag_theta0"] + t, None, None, spec, summary) for t in range(len(th0))}
    for t in range(len(th0)):
        for i in sel:
            prof, cref = profs[i]
            xd = sims(field, N, c1, np.tile(th0[t], (R, 1)), bc["tag_theta0"] + t, prof, cref, spec, summary)
            blocks.append(dict(i=i, t=t, gid=5 * i + t + 1, xd=xd))
    nb = len(blocks)
    X = np.concatenate([b["xd"] for b in blocks] + [xa[b["t"]] for b in blocks])
    SIG = np.concatenate([np.tile(sig[b["t"]], (R, 1)) for b in blocks] * 2)
    TH = np.concatenate([np.tile(th0[b["t"]], (R, 1)) for b in blocks] * 2)
    s_n, leak_n = draw_proj(raw, X, S, rc["seed_none"], lo, hi)
    mean_n = s_n.mean(0).numpy().astype(float)
    keys = dict(set=set_, field=field, N=N, summary=summary)
    if phase == 1:
        s_fid = {t: sims(field, N, c1, np.tile(th0[t], (Dc["n_fid"], 1)), Dc["tags"]["fid"], None, None, spec, summary) for t in range(len(th0))}
        D = {i: [] for i in sel}
        for t in range(len(th0)):
            base_pm = np.zeros((2, 2, Dc["K"], s_fid[t].shape[1]))
            alt = {i: np.zeros_like(base_pm) for i in sel}
            for k in range(2):
                for j, sgn in enumerate((-1, 1)):
                    thp = np.tile(th0[t] + sgn * sig[t][k] * np.eye(2)[k], (Dc["K"], 1))
                    base_pm[k, j] = sims(field, N, c1, thp, Dc["tags"]["points"], None, None, spec, summary)
                    for i in sel:
                        alt[i][k, j] = sims(field, N, c1, thp, Dc["tags"]["points"], profs[i][0], profs[i][1], spec, summary)
            for i in sel:
                D[i].append(m7.template_sensitivity(alt[i] - base_pm, base_pm, s_fid[t], sig[t])["D"])
        rows = []
        for i in sel:
            gi = [j for j, b in enumerate(blocks) if b["i"] == i]
            e = np.stack([((mean_n - TH) / SIG)[j * R:(j + 1) * R].mean(0) for j in gi])
            bias = np.linalg.norm(e, axis=1)
            tdag = np.stack([mean_n[j * R:(j + 1) * R].mean(0) for j in gi])
            sg = np.stack([sig[blocks[j]["t"]] for j in gi])
            inc = np.all((tdag - 3 * sg >= lo) & (tdag + 3 * sg <= hi), axis=1)
            pop = inc & (bias >= BIAS_LO) & (bias <= BIAS_HI)
            dmax = float(max(D[i]))
            mb = float(np.median(bias[pop])) if pop.any() else np.nan
            r = dict(label=LABEL[set_], **keys, operator=U[i]["operator"], domain=U[i]["domain"], strength=U[i]["strength"],
                     **{f"D_t{t}": D[i][t] for t in range(len(th0))}, D_max=dmax,
                     D_class="low" if dmax <= D_LOW else ("high" if dmax >= D_HIGH else "middle"),
                     **{f"sigma_lnA_t{t}": sig[t][0] for t in range(len(th0))}, **{f"sigma_n_t{t}": sig[t][1] for t in range(len(th0))},
                     n_groups=len(gi), n_inc3=int(inc.sum()), n_pop=int(pop.sum()), n_above10=int((inc & (bias > BIAS_HI)).sum()),
                     median_bias=mb, P=dmax ** 5 * mb if pop.any() else np.nan, nonfinite=int((~np.isfinite(mean_n)).sum()))
            r["P_le_01"] = bool(r["P"] <= P_MAX) if np.isfinite(r["P"]) else None
            rows.append(r)
        return pd.DataFrame(rows), f"phase 1 {field} N={N} {summary}: {len(sel)} units, {time.time() - t0:.0f} s"

    # ---- phase 2 ----------------------------------------------------------------------------------------------------------------
    def template_fn(th_ref):
        out = np.empty_like(X)
        for half in (0, 1):
            for j, b in enumerate(blocks):
                sl = slice((half * nb + j) * R, (half * nb + j + 1) * R)
                out[sl] = template(field, N, c1, th_ref[sl], tag0 + b["gid"], profs[b["i"]][0], profs[b["i"]][1], spec, summary)
        return out

    proj = m7.BoxEnsemble(ens, lo, hi)

    def mean_fn(xc):
        return m7.draw(proj, xc, S, rc["seed_iter"]).mean(0).numpy().astype(float)

    it = m7.iterate_template(X, mean_n, template_fn, mean_fn, SIG, tol=TOL, max_iter=T_ITER)
    mean_o = mean_fn(X - template_fn(TH))
    th_prev = it["history"][it["n_iter"] - 1, np.arange(len(X))]
    xc = X - template_fn(th_prev)
    s_c, leak_c = draw_proj(raw, xc, S, rc["seed_iter"] + 1, lo, hi)
    th_t = torch.as_tensor(TH, dtype=torch.float32)
    lp_cc, lp_nc, lp_cn, lp_nn = m7.logp(proj, s_c, xc), m7.logp(proj, s_c, X), m7.logp(proj, s_n, xc), m7.logp(proj, s_n, X)
    lp_c_t, lp_n_t = m7.logp(proj, th_t[None], xc)[0], m7.logp(proj, th_t[None], X)[0]
    _, f_mix = m7.mixture_remedy(0.5, s_c, s_n, lp_cc, lp_nc, lp_cn, lp_nn, lp_c_t, lp_n_t)
    f_mix = f_mix.numpy()
    rows = []
    for half, cls in ((0, "D1"), (1, "A1m")):
        for j, b in enumerate(blocks):
            u = U[b["i"]]
            sl = slice((half * nb + j) * R, (half * nb + j + 1) * R)
            d = pd.DataFrame(dict(cls=cls, **keys, operator=u["operator"], domain=u["domain"], strength=u["strength"], theta0_idx=b["t"], rep=np.arange(R),
                                  n_iter=it["n_iter"][sl], converged=it["converged"][sl], leak_none=leak_n[sl], leak_iter=leak_c[sl],
                                  c68_mix=(f_mix[sl] <= 0.68).astype(float), c95_mix=(f_mix[sl] <= 0.95).astype(float)))
            for name, m in (("none", mean_n), ("onestep", it["history"][1]), ("iter", it["theta"]), ("oracle", mean_o)):
                e = (m[sl] - TH[sl]) / SIG[sl]
                d[f"e_{name}_lnA"], d[f"e_{name}_n"] = e[:, 0], e[:, 1]
            rows.append(d)
    return pd.concat(rows, ignore_index=True), f"phase 2 {field} N={N} {summary}: {len(sel)} units, {time.time() - t0:.0f} s"


# ------------------------------------------------------------------------------------------------------------------------------
# phase 2 statistics
# ------------------------------------------------------------------------------------------------------------------------------
UKEY = ["field", "N", "summary", "operator", "strength"]


def group_arrays(o):
    """Per (unit, theta0) group: D1 errors (G, R, 2) for each remedy, matched A1 `none` errors and mixture coverage indicators."""
    o = o.sort_values(UKEY + ["theta0_idx", "cls", "rep"]).reset_index(drop=True)
    d1, a1 = o[o.cls == "D1"], o[o.cls == "A1m"]
    gk = d1.groupby(UKEY + ["theta0_idx"], sort=True)
    meta = gk.first().reset_index()[UKEY + ["theta0_idx", "domain"]]
    R = int(gk.size().iloc[0])
    G = len(meta)
    arr = lambda df, c: df[c].to_numpy().reshape(G, R)
    E = {n: np.stack([arr(d1, f"e_{n}_lnA"), arr(d1, f"e_{n}_n")], -1) for n in ("none", "onestep", "iter", "oracle")}
    E["a1"] = np.stack([arr(a1, "e_none_lnA"), arr(a1, "e_none_n")], -1)
    C = {f"{c}_{k}": arr(df, f"{k}_mix") for c, df in (("D", d1), ("A", a1)) for k in ("c68", "c95")}
    extra = dict(n_iter=arr(d1, "n_iter"), converged=arr(d1, "converged"), leak_none=arr(d1, "leak_none"), leak_iter=arr(d1, "leak_iter"))
    return meta, E, C, extra


def stats_from(meta, E, C, ph1, idx=None):
    """All claim statistics for one resample (idx (G, R) realization indices; None = the data)."""
    take = (lambda a: a) if idx is None else (lambda a: np.take_along_axis(a, idx[..., None] if a.ndim == 3 else idx, axis=1))
    gn = {n: np.linalg.norm(take(E[n]).mean(1), axis=1) for n in E}
    m = meta.copy()
    for n in gn:
        m[n] = gn[n]
    m["floor"] = m.groupby(UKEY)["a1"].transform("median")
    m = m.merge(ph1[UKEY + ["D_class", "P", "D_max", "median_bias"]], on=UKEY, how="left")
    tdag_ok = m["inc3"].to_numpy() if "inc3" in m else None
    pop = m.inc3 & (m.none >= BIAS_LO) & (m.none <= BIAS_HI)
    m["x_one"], m["x_iter"], m["io"] = m.onestep - m.floor, m["iter"] - m.floor, m["iter"] - m.oracle
    med = lambda s: float(s.median()) if len(s) else np.nan
    P_ = m[pop]
    low, high = P_[P_.D_class == "low"], P_[P_.D_class == "high"]
    hp = high[high.P <= P_MAX]
    out = dict(C1=med(low.x_one), C2=med(high[high.none >= 2].x_one), C3=med(hp.x_iter), C4=med(P_[P_.P > P_MAX].io),
               C5_hiP_k=med(hp[hp.domain == "k"].x_iter), C5_hiP_pix=med(hp[hp.domain == "pixel"].x_iter),
               C5_low_k=med(low[low.domain == "k"].x_one), C5_low_pix=med(low[low.domain == "pixel"].x_one),
               middle_one=med(P_[P_.D_class == "middle"].x_one), middle_iter=med(P_[P_.D_class == "middle"].x_iter))
    out["C5a"] = abs(out["C5_hiP_k"] - out["C5_hiP_pix"])
    out["C5b"] = abs(out["C5_low_k"] - out["C5_low_pix"])
    cc = {k: take(v) for k, v in C.items()}
    lm = (pop & (m.D_class == "low")).to_numpy()
    hm = (pop & (m.D_class == "high")).to_numpy()
    for name, mk in (("C6", lm), ("C6_high", hm)):
        if mk.any():
            out[name] = max(abs(pi * cc[f"D_c{lv}"][mk].mean() + (1 - pi) * cc[f"A_c{lv}"][mk].mean() - lv / 100) for pi in PIS for lv in (68, 95))
        else:
            out[name] = np.nan
    return out, m, pop


def summarize(set_, B, seed=0):
    from scipy import stats
    c1, _, _, _ = configs(set_)
    lo, hi = np.array(c1["prior"]["lo"], float), np.array(c1["prior"]["hi"], float)
    ph1 = pd.read_csv(ROOT / "results" / "summary" / f"m7b_{set_}_phase1.csv")
    o = pd.concat([pd.read_parquet(p) for p in sorted((ROOT / "results" / f"m7b_{set_}").glob("phase2_*.parquet"))], ignore_index=True)
    nonfinite = o.filter(like="e_").isna().sum().sum() + (~np.isfinite(o.filter(like="e_").to_numpy())).sum()
    bad = o[~np.isfinite(o.filter(like="e_").to_numpy()).all(1)][UKEY].drop_duplicates()
    if len(bad):
        o = o.merge(bad.assign(_bad=1), on=UKEY, how="left")
        o = o[o._bad.isna()].drop(columns="_bad")
    meta, E, C, extra = group_arrays(o)
    # inclusion at 3 sigma from the uncorrected group-mean posterior mean (theta_dagger)
    srt = o[o.cls == "D1"].sort_values(UKEY + ["theta0_idx", "rep"])
    g = srt.groupby(UKEY + ["theta0_idx"], sort=True)
    sg = g[["e_none_lnA", "e_none_n"]].mean().to_numpy()
    sig = ph1.set_index(UKEY)
    sig_arr = np.array([[sig.loc[tuple(r[k] for k in UKEY), f"sigma_lnA_t{r['theta0_idx']}"], sig.loc[tuple(r[k] for k in UKEY), f"sigma_n_t{r['theta0_idx']}"]]
                        for _, r in meta.iterrows()])
    th0 = np.random.default_rng(c1["theta0_seed"]).uniform(c1["theta0_box"]["lo"], c1["theta0_box"]["hi"], (c1["n_theta0"], 2))
    tdag = th0[meta.theta0_idx.to_numpy()] + sg * sig_arr
    meta["inc3"] = np.all((tdag - 3 * sig_arr >= lo) & (tdag + 3 * sig_arr <= hi), axis=1)
    point, m, pop = stats_from(meta, E, C, ph1)
    rng = np.random.default_rng(seed)
    Gn, R = E["none"].shape[:2]
    boots = [stats_from(meta, E, C, ph1, rng.integers(0, R, (Gn, R)))[0] for _ in range(B)]
    q = lambda k: (np.nanpercentile([b[k] for b in boots], 5), np.nanpercentile([b[k] for b in boots], 95)) if np.isfinite(point[k]) else (np.nan, np.nan)
    # consistency with phase 1 (population counts and unit median bias)
    chk = m[pop].groupby(UKEY).none.median().rename("mb2").reset_index().merge(ph1[UKEY + ["median_bias"]], on=UKEY)
    max_mb_diff = float(np.abs(chk.mb2 - chk.median_bias).max()) if len(chk) else 0.0
    n_pop = int(pop.sum())
    ver = lambda ok: "PASS" if ok else "FAIL"
    U = lambda v: not np.isfinite(v)
    rows = [
        dict(claim="C1 low-D control: pooled one-step excess, low-D units", rule="<= 0.05", stat=point["C1"], verdict="UNDEFINED" if U(point["C1"]) else ver(point["C1"] <= MARGIN)),
        dict(claim="C2 mechanism: pooled one-step excess, high-D units, bias >= 2 sigma", rule="> 0.05", stat=point["C2"], verdict="UNDEFINED" if U(point["C2"]) else ver(point["C2"] > MARGIN)),
        dict(claim="C3 remedy: pooled iterated excess, high-D units with P <= 0.1", rule="<= 0.05", stat=point["C3"], verdict="UNDEFINED" if U(point["C3"]) else ver(point["C3"] <= MARGIN)),
        dict(claim="C4 limit: pooled (iterated - oracle), units with P > 0.1", rule="> 0.05", stat=point["C4"], verdict="UNDEFINED" if U(point["C4"]) else ver(point["C4"] > MARGIN)),
        dict(claim="C5a domain: |k - pixel| pooled iterated excess, high-D P <= 0.1", rule="<= 0.05", stat=point["C5a"], verdict="UNDEFINED" if U(point["C5a"]) else ver(point["C5a"] <= MARGIN)),
        dict(claim="C5b domain: |k - pixel| pooled one-step excess, low-D", rule="<= 0.05", stat=point["C5b"], verdict="UNDEFINED" if U(point["C5b"]) else ver(point["C5b"] <= MARGIN)),
        dict(claim="C6 mixture: max |coverage error|, low-D units", rule="<= 0.03", stat=point["C6"], verdict="UNDEFINED" if U(point["C6"]) else ver(point["C6"] <= MIX_MAX)),
        dict(claim="C6 mixture, high-D units (reported, not judged)", rule="-", stat=point["C6_high"], verdict="reported"),
        dict(claim="middle-D: pooled one-step excess (reported, not judged)", rule="-", stat=point["middle_one"], verdict="reported"),
        dict(claim="middle-D: pooled iterated excess (reported, not judged)", rule="-", stat=point["middle_iter"], verdict="reported"),
    ]
    keymap = ["C1", "C2", "C3", "C4", "C5a", "C5b", "C6", "C6_high", "middle_one", "middle_iter"]
    for r, k in zip(rows, keymap):
        r["ci90_lo"], r["ci90_hi"] = q(k)
    for k in ("C5_hiP_k", "C5_hiP_pix", "C5_low_k", "C5_low_pix"):
        rows.append(dict(claim=f"C5 component {k}", rule="-", stat=point[k], verdict="component", ci90_lo=q(k)[0], ci90_hi=q(k)[1]))
    # per-unit table and the secondary Spearman
    u = m[pop].groupby(UKEY).agg(n_pop=("none", "size"), unit_bias=("none", "median"), one=("x_one", "median"), itx=("x_iter", "median"), io=("io", "median"),
                                 floor=("floor", "first")).reset_index()
    u = ph1[["label"] + UKEY + ["domain", "D_max", "D_class", "P", "median_bias", "n_inc3", "n_above10"]].merge(u, on=UKEY, how="left")
    conv = pd.DataFrame(dict(not_conv=(~extra["converged"].astype(bool)).sum(1), n_iter=extra["n_iter"].mean(1), leak_n=extra["leak_none"].mean(1), leak_i=extra["leak_iter"].mean(1)))
    conv = pd.concat([meta[UKEY], conv], axis=1).groupby(UKEY).agg(not_converged=("not_conv", "sum"), mean_iterations=("n_iter", "mean"),
                                                                    mean_leak_none=("leak_n", "mean"), mean_leak_iter=("leak_i", "mean")).reset_index()
    u = u.merge(conv, on=UKEY, how="left")
    sp = u[(u.D_max > D_LOW) & u.one.notna()]
    rho, pval = stats.spearmanr(sp.one, sp.D_max * sp.unit_bias) if len(sp) > 2 else (np.nan, np.nan)
    rows.append(dict(claim="Secondary: Spearman(one-step excess, D_max x bias), units with D_max > 0.03", rule="expected >= 0.5 (not a verdict)", stat=rho,
                     verdict="secondary", ci90_lo=np.nan, ci90_hi=np.nan, n=len(sp)))
    cl = pd.DataFrame(rows)
    cl.insert(0, "label", LABEL[set_])
    cl["n_groups_population"] = n_pop
    a10 = m[m.inc3 & (m.none > BIAS_HI)].groupby(UKEY).agg(n_groups=("none", "size"), median_bias=("none", "median"), one=("onestep", "median"),
                                                          iter=("iter", "median"), oracle=("oracle", "median"), floor=("floor", "first")).reset_index()
    a10.insert(0, "label", LABEL[set_] + "; descriptive (bias > 10 sigma)")
    out = ROOT / "results" / "summary"
    cl.to_csv(out / f"m7b_{set_}_phase2_claims.csv", index=False)
    u.rename(columns={"one": "onestep_excess", "itx": "iter_excess", "io": "iter_minus_oracle", "floor": "cell_floor"}).to_csv(out / f"m7b_{set_}_phase2_units.csv", index=False)
    a10.to_csv(out / f"m7b_{set_}_phase2_above10.csv", index=False)
    pd.set_option("display.width", 250, "display.max_rows", 200, "display.max_colwidth", 90)
    print(cl.drop(columns="label").round(4).to_string(index=False))
    nc = extra["converged"].astype(bool)
    print(f"population groups {n_pop}; groups excluded at 3 sigma {int((~meta.inc3).sum())} of {len(meta)}; above 10 sigma {int((m.inc3 & (m.none > BIAS_HI)).sum())}")
    print(f"non-finite values {int(nonfinite)} (isolated units {len(bad)}); NaN in claim statistics C1-C6: {int(cl.iloc[:7].stat.isna().sum())}")
    print(f"not converged (D1 obs): {int((~nc).sum())} of {nc.size}; iterations (D1 obs) {np.bincount(extra['n_iter'].ravel(), minlength=T_ITER + 1)[1:].tolist()}")
    print(f"phase-1 consistency: max |unit median bias, phase 2 - phase 1| = {max_mb_diff:.2e}")
    print(f"projected mass: uncorrected mean {extra['leak_none'].mean():.4f} (max {extra['leak_none'].max():.3f}); iterated mean {extra['leak_iter'].mean():.4f} (max {extra['leak_iter'].max():.3f})")
    return cl, u


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=("dev", "heldout"), required=True)
    ap.add_argument("--phase", type=int, choices=(1, 2), required=True)
    ap.add_argument("--processes", type=int, default=4)
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args()
    c1, _, ops, _ = configs(a.set)                       # held-out: seal check + opening line, then parse
    p1 = ROOT / "results" / "summary" / f"m7b_{a.set}_phase1.csv"
    outd = ROOT / "results" / f"m7b_{a.set}"
    if a.phase == 2:
        h = require_committed(p1)
        print(f"phase-1 classification committed at {h}")
    jobs = [(a.set, a.phase, f, N, s, None) for N in sorted(c1["areas"], reverse=True) for f in c1["fields"] for s in SUMMARIES]
    t0 = time.time()
    if not a.summary_only:
        res = []
        with ProcessPoolExecutor(max_workers=a.processes) as ex:
            for df, msg in ex.map(job, jobs):
                print(f"[{time.time() - t0:6.0f} s] {msg}", flush=True)
                res.append(df)
                if a.phase == 2:
                    outd.mkdir(parents=True, exist_ok=True)
                    r0 = df.iloc[0]
                    df.to_parquet(outd / f"phase2_{r0.field}_{r0.N}_{r0.summary}.parquet")
        if a.phase == 1:
            p = pd.concat(res, ignore_index=True)
            p.to_csv(p1, index=False)
            print(p.drop(columns=["label", "set"] + [c for c in p.columns if c.startswith("sigma_")]).round(4).to_string(index=False))
            print(f"phase 1 written: {p1.relative_to(ROOT)} (sha256 {hashlib.sha256(p1.read_bytes()).hexdigest()}); NaN in D: {int(p.filter(like='D_').select_dtypes('number').isna().sum().sum())}; "
                  f"units without population: {int(p.P.isna().sum())}. Commit it before phase 2. wall {time.time() - t0:.0f} s")
            return
    summarize(a.set, a.B)
    print(f"wall {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
