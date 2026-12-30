"""M7 Part B driver (docs/M7_protocol_DRAFT.md sec. 4.3-4.5): the frozen Part A pipeline, run once on the sealed held-out family.

Usage:
    python scripts/run_m7_partB.py [--heldout-root DIR] [--families all|pixel] [--steps h1 h2 cnn m7 mix] [--scale full|smoke] [--suffix S]

Order of operations (nothing below is reordered):
  1. Seal check. Both sealed files are hashed and compared with configs/heldout.sha256 BEFORE anything parses them; a mismatch or a
     missing entry raises heldout.SealError and nothing is written.
  2. Parse. The sealed files' structure is not the schema of src/msbi/heldout.py (written before opening), so they are parsed by
     scripts/heldout_pixel.load and scripts/heldout_kspace.load (transcriptions of the opened files, 29 Dec 2026). At the real root
     their data must equal the transcription exactly; a stand-in root (tests) may change numbers only.
  3. Held-out alternative simulator, installed at run time (src/ is frozen at tag m7-dev and is not changed):
       * pixel families (two separate profiles, "pixel_window" and "sparse_artifacts", as the sealed file defines them): the
         spectrum is unchanged and every map simulated under that profile goes through its operator before the summary (PS, l1,
         peaks or the CNN). The decision is taken from the calling frame (simulate._batch's `prof`, m7.summaries_at's `profile`), so
         the base simulator and every development profile are untouched (sentinel and tests: bitwise identical). Artifact
         positions use default_rng([seed, N, map_index]) with map_index = tag * 2**32 + row (heldout_pixel.map_index; the reading of
         "map_index" in this pipeline is an interpretation for the user to verify).
       * k-space families ("H-osc", "H-lowk", "H-floor"): delta_lnP(k) from scripts/heldout_kspace.py at the configs' multiplier m,
         applied as the development profiles are (simulate._profile).
       * amplitude: the pixel families have no amplitude; the configs' amplitude grid is kept unchanged, so the m values give
         identical maps (WP1/WP2; de-duplicated by m7_partB_verdicts.py) or the same observations with independent templates (M7).
     The hook is installed in this process and, through the MSBI_HELDOUT_ROOT environment variable and the spawn re-import of
     this module, in every worker process (it re-verifies the seal there).
  4. Runs, each with a held-out copy of its Part A config (configs/*_heldout.yaml: experiment name and profile source changed only;
     "heldout" is replaced by the family's profile names): H1 run_wp1.py (wp1, wp1c, wp1pq); H2 run_wp2.py and run_wp2_cnn.py
     (4 CNN seeds, M5_DIR=wp2cnn_norm); remedies run_m7_dev.py and run_m7_mixture.py. Frozen NPEs only; nothing is trained.
  5. results/m7partB/<run_id>/meta.json: commit, tags at HEAD, `git diff m7-dev --stat`, seal hashes, profile names, per-step wall
     times and the resolved configs. The verdicts are printed by scripts/m7_partB_verdicts.py.
Before each step a sentinel (one fixed seed, every cell x summary of the step, in this process and in a spawned worker) checks that
the base and O1 summaries equal the values computed before the hook existed (src/ = tag m7-dev) bitwise and that every held-out profile differs from base
(relative difference > SENTINEL_RTOL); a failure is logged to meta.json and stops the run. Every rejection-sampling call follows the
acceptance rule (user decision 29 Dec): fewer than ACCEPT_MIN x ACCEPT_DRAWS accepted in the first ACCEPT_DRAWS proposals is a
sampling failure ("posterior outside prior box"); every posterior call's acceptance is logged in meta.json. Every warning of every process is recorded
(category, message, location, count) in meta.json. Amplitude-free copies are checked and de-duplicated by m7_partB_verdicts.py.
--scale smoke shrinks every size (code check on the stand-in only; never for the real run).
"""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import scipy.fft as sfft
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from msbi import heldout, io, simulate, summaries  # noqa: E402
import heldout_kspace as HK  # noqa: E402
import heldout_pixel as HX  # noqa: E402

SEAL_REL, KS_REL, PIX_REL = "configs/heldout.sha256", "configs/heldout.yaml", "configs/heldout_pixel.yaml"
PIXEL_PROFILES, KSPACE_PROFILES = list(HX.NAMES), list(HK.NAMES)
ENV_ROOT, ENV_FAM, ENV_WARN, ENV_FAIL = "MSBI_HELDOUT_ROOT", "MSBI_HELDOUT_FAMILIES", "MSBI_PARTB_WARNLOG", "MSBI_PARTB_FAILLOG"
ENV_CACHE, ENV_HITS, ENV_ACC = "MSBI_PARTB_FAILCACHE", "MSBI_PARTB_CACHEHITS", "MSBI_PARTB_ACCEPTLOG"
ACCEPT_DRAWS, ACCEPT_MIN = 1_000_000, 1e-4                             # user decision 29 Dec: < 1e-4 accepted in the first 1e6 proposals = outside the box
AMPLITUDE_FREE = list(PIXEL_PROFILES)                                   # profiles without an amplitude: m copies must be identical (WP1/WP2/CNN)
CONFIGS = {  # step -> [(Part A config, held-out config)]
    "h1": [("wp1_lognormal", "wp1_heldout"), ("wp1_controlled", "wp1c_heldout"), ("wp1_physical_q", "wp1pq_heldout")],
    "h2": [("wp2_influence", "wp2_influence_heldout")],
    "cnn": [("wp2_influence", "wp2_influence_heldout")],
    "m7": [("m7_dev", "m7_dev_heldout")],
    "mix": [("m7_dev", "m7_dev_heldout")],
}
CNN_SEEDS = ("mps_seed0", "mps_seed1", "mps_seed2", "cpu_seed0")
CNN_EXPERIMENT = "m5fix_cnninf_ho"
SMOKE = {
    "h1": dict(areas=[64], fields=["gaussian", "lognormal"], n_sims=16, batch=8, calib_maps=8, half_step_check_max_N=0, bootstrap={"B": 20, "seed": 7}, workers=2),
    "h2": dict(areas=[64], fields=["gaussian"], summary_names=["ps"], n_theta0=1, amplitudes=[1.0, 2.0], K=[1, 5, 25], n_fid=75, n_alt=50, n_truth=25, n_forward=32,
               S_truth=50, S_direct=50, processes=1),            # run_cell_m4 simulates in batches of 25: sizes are multiples of 25
    "cnn": dict(n_theta0=1, amplitudes=[1.0, 2.0], K=[1, 5, 25], n_fid=75, n_alt=50, n_truth=25, n_forward=32, S_truth=50, S_direct=50),
    "m7": dict(areas=[64], fields=["gaussian"], summary_names=["ps"], n_real=2, n_a1_prior=4, n_d2_real=3, S=200, n_sigma_maps=10, amplitudes=[0.5, 2.0],
               d2_truths=[[0.0, 0.5], [0.0, 3.5]], processes=1),
}
SMOKE["mix"] = SMOKE["m7"]

_STATE = {"pix": None, "ks": None, "pix_names": [], "ks_names": [], "installed": False, "failures": []}


# ------------------------------------------------------------------------------------------------------------------------------
# 1-2. seal check, then parse
# ------------------------------------------------------------------------------------------------------------------------------
def verify_seals(root):
    """Hash both sealed files against the seal list; raises heldout.SealError on a mismatch or a missing entry. Reads bytes only."""
    root = Path(root)
    seal = heldout.read_seal(root / SEAL_REL)
    for rel in (KS_REL, PIX_REL):
        if rel not in seal:
            raise heldout.SealError(f"{rel}: no entry in {SEAL_REL}")
        heldout.verify_seal(root / rel, seal[rel])
    return seal


def load_family(root, families="all"):
    """(pixel spec, k-space spec or None, seal). The seal check of BOTH files precedes any parse. At the real root the parsed data must
    equal the transcriptions in scripts/heldout_pixel.py and scripts/heldout_kspace.py."""
    root = Path(root)
    seal = verify_seals(root)
    real = root.resolve() == ROOT.resolve()
    if families not in ("all", "pixel"):
        raise ValueError(f"families must be 'all' or 'pixel', not {families!r}")
    pix = HX.load(root / PIX_REL, require_transcription=real)
    ks = HK.load(root / KS_REL, require_transcription=real) if families == "all" else None
    return pix, ks, seal


def heldout_names(pix, ks):
    return list(pix["families"]) + (list(ks["profiles"]) if ks else [])


# ------------------------------------------------------------------------------------------------------------------------------
# 3. held-out alternative simulator (run-time hook; src/ unchanged)
# ------------------------------------------------------------------------------------------------------------------------------
def _caller():
    """(profile, seed tag, first row) of the simulation that is calling the summary: simulate._batch (`prof`, `seed_tag`, rows
    index * n ...) or m7.summaries_at (`profile`, `tag`, rows i ...); profile None for the base simulator (simulate._prior_batch,
    calibration) and any other caller."""
    f = sys._getframe(2)
    for _ in range(8):
        if f is None:
            return None, None, None
        co, loc = f.f_code, f.f_locals
        if co.co_name == "_batch" and co.co_filename.endswith("simulate.py"):
            return loc.get("prof"), loc.get("seed_tag"), loc.get("index", 0) * loc.get("n", 0)
        if co.co_name == "summaries_at" and co.co_filename.endswith("m7.py"):
            return loc.get("profile"), loc.get("tag"), loc.get("i")
        if co.co_name in ("_prior_batch", "calibrate_spec"):
            return None, None, None
        f = f.f_back
    return None, None, None


def install(pix_spec, ks_spec=None):
    """Patch simulate._profile, summaries.summarize and CnnSpec.fn (idempotent; a second call replaces the specs)."""
    _STATE.update(pix=pix_spec, ks=ks_spec, pix_names=list(pix_spec["families"]), ks_names=list(ks_spec["profiles"]) if ks_spec else [])
    if _STATE["installed"]:
        return
    orig_profile, orig_summarize, orig_fn = simulate._profile, summaries.summarize, simulate.CnnSpec.fn
    from msbi import wp2
    orig_pmf = wp2.posterior_mean_fn

    def _profile(name, N, pixel, kmax, m, kmin=None):
        if name in _STATE["pix_names"]:
            return None                                   # spectrum unchanged; the maps go through the pixel operator
        if name in _STATE["ks_names"]:
            return HK.profile(_STATE["ks"], name, m)
        return orig_profile(name, N, pixel, kmax, m, kmin)

    def _summarize(xk, grid, spec):
        prof, tag, row0 = _caller()
        if prof in _STATE["pix_names"]:
            N = xk.shape[-2]
            xk = sfft.rfft2(HX.apply(_STATE["pix"], prof, sfft.irfft2(xk, s=(N, N)), tag, row0))
        return orig_summarize(xk, grid, spec)

    def _fn(self, maps):
        prof, tag, row0 = _caller()
        if prof in _STATE["pix_names"]:
            maps = HX.apply(_STATE["pix"], prof, maps, tag, row0).astype(np.asarray(maps).dtype)
        return orig_fn(self, maps)

    def _posterior_mean_fn(ens, S, seed, batch=1000):
        return isolate_sampling_failures(orig_pmf, ens, S, seed, batch)

    simulate._profile, summaries.summarize, simulate.CnnSpec.fn, wp2.posterior_mean_fn = _profile, _summarize, _fn, _posterior_mean_fn
    install_acceptance_rule()
    _STATE["installed"] = True


# ------------------------------------------------------------------------------------------------------------------------------
# sampling failures (user decision 29 Dec: isolate, count, secondary table). In wp2.run_cell_m4 the posterior means of one profile
# case (its truth runs, paired direct runs and unpaired direct runs) are computed by functions from wp2.posterior_mean_fn, which seed
# torch on every call, so one call cannot change another. If rejection sampling accepts no sample for such a call, or fewer than 100
# of its first 10^6 proposals (the acceptance rule below; sbi LowAcceptanceError: the posterior lies outside the prior box), the case is recorded as "posterior outside prior box" and that call
# is recomputed with the flow's raw samples projected onto the box (m7.BoxEnsemble, as in M7 Part A). The verdict script drops
# every recorded case from the primary tables (counting it) and shows it only in a secondary, exploratory table. A failure on the
# base-simulator inputs of a cell is not a profile case and is raised as before.
# ------------------------------------------------------------------------------------------------------------------------------
def _wp2_case(x):
    """(case dict, call) if x is a profile case's input in the calling wp2.run_cell_m4 frame, else None."""
    f = sys._getframe(2)
    if f is None or f.f_code.co_name != "run_cell_m4":
        return None
    loc = f.f_locals
    xa, xu = loc.get("xa"), loc.get("xu")
    x = np.asarray(x)
    if xu is not None and np.shares_memory(x, xu):
        call = "direct_unpaired"
    elif xa is not None and np.shares_memory(x, xa):
        call = "truth" if x.__array_interface__["data"][0] == xa.__array_interface__["data"][0] else "direct_paired"
    else:
        return None
    case = dict(field=loc["field"], N=int(loc["N"]), summary=loc["summary"], theta0_idx=int(loc["t"]), profile=loc["p"], amp=float(loc["m"]))
    return case, call, (np.asarray(loc["lo"]), np.asarray(loc["hi"]))


# Exact cache of failed calls (technical-lead decision 29 Dec, option C). A call is fully determined by its input bytes, the posterior
# (the member networks' parameters), the seed, the sample count and the batch size (wp2.posterior_mean_fn seeds torch on every call),
# so a call identical in all of these fails identically and its box-projected result is bitwise the same. Amplitude-free profiles
# repeat byte-identical calls at every m; the cache skips the repeats. Only failures are cached; a success is never stored. The cache
# lives in this run's results folder (MSBI_PARTB_FAILCACHE) and every hit is logged (MSBI_PARTB_CACHEHITS -> meta.json).
_ENS_IDS = {}


def _posterior_id(ens):
    """SHA-256 of the wrapper chain's type names and every member network's parameters (names, dtypes, shapes, bytes)."""
    import torch
    if id(ens) in _ENS_IDS and _ENS_IDS[id(ens)][0] is ens:
        return _ENS_IDS[id(ens)][1]
    h = hashlib.sha256()

    def walk(o, depth=0):
        if depth > 6 or o is None:
            return
        h.update(type(o).__name__.encode())
        if isinstance(o, torch.nn.Module):
            for k, v in o.state_dict().items():
                t = v.detach().cpu().contiguous()
                h.update(f"{k}|{t.dtype}|{tuple(t.shape)}".encode())
                h.update(t.numpy().tobytes())
            return
        for attr in ("members", "ens", "posterior_estimator", "cnn", "flow"):
            v = getattr(o, attr, None)
            for x in (v if isinstance(v, (list, tuple)) else [v]):
                walk(x, depth + 1)
    walk(ens)
    _ENS_IDS[id(ens)] = (ens, h.hexdigest())
    return _ENS_IDS[id(ens)][1]


def failure_key(x, ens, S, seed, batch):
    x = np.ascontiguousarray(np.asarray(x, dtype=np.float32))                # the bytes the posterior actually receives
    h = hashlib.sha256()
    h.update(f"{x.shape}|{S}|{seed}|{batch}|{_posterior_id(ens)}".encode())
    h.update(x.tobytes())
    return h.hexdigest()


def isolate_sampling_failures(orig_pmf, ens, S, seed, batch=1000):
    f = orig_pmf(ens, S, seed, batch)

    def g(x):
        cache = os.environ.get(ENV_CACHE)
        key = None
        found = _wp2_case(x)
        if cache and found is not None:
            key = failure_key(x, ens, S, seed, batch)
            hit = Path(cache) / f"{key}.npz"
            if hit.exists():
                case, call, _ = found
                z = np.load(hit)
                first = json.loads(str(z["record"]))
                rec = dict(case, call=call, n_obs=len(x), reason="posterior outside prior box", message=first["message"],
                           **{k: first.get(k) for k in ACC_FIELDS}, cache_hit=key)
                _log_failure(rec)
                _log_acceptance(found, len(x), [], cache_hit=rec)
                if os.environ.get(ENV_HITS):
                    with open(os.environ[ENV_HITS], "a") as fh:
                        fh.write(json.dumps(dict(key=key, case=case, call=call, first=dict((k, first[k]) for k in FAIL_ID))) + "\n")
                return z["means"]
        _STATE["acc_sub"] = []
        try:
            out = f(x)
            _log_acceptance(found, len(x), _STATE.pop("acc_sub", []))
            return out
        except Exception as e:                                     # noqa: BLE001
            sub = _STATE.pop("acc_sub", [])
            _log_acceptance(found, len(x), sub)
            if type(e).__name__ != "LowAcceptanceError":
                raise
            if found is None:
                raise
            case, call, (lo, hi) = found
            from msbi import m7
            last = sub[-1] if sub else {}
            rec = dict(case, call=call, n_obs=len(x), reason="posterior outside prior box", message=str(e).splitlines()[0][:200],
                       rule=last.get("outcome"), acceptance_min=last.get("acc_first_min", last.get("acc_min")),
                       accepted_min=last.get("accepted_first_min", last.get("accepted_min")), proposals=last.get("proposed"))
            _log_failure(rec)
            means = orig_pmf(m7.BoxEnsemble(ens, lo, hi), S, seed, batch)(x)
            if cache:
                key = key or failure_key(x, ens, S, seed, batch)
                Path(cache).mkdir(parents=True, exist_ok=True)
                tmp = Path(cache) / f".{key}.{os.getpid()}.npz"
                np.savez(tmp, means=means, record=np.array(json.dumps(rec)))
                os.replace(tmp, Path(cache) / f"{key}.npz")
            return means
    return g


FAIL_ID = ("field", "N", "summary", "theta0_idx", "profile", "amp", "call")
ACC_FIELDS = ("rule", "acceptance_min", "accepted_min", "proposals")


# ------------------------------------------------------------------------------------------------------------------------------
# acceptance rule (user decision 29 Dec, after opening and before any held-out result was seen; only failure counts had been seen).
# A posterior call counts as "outside the prior box" when the acceptance in the first ACCEPT_DRAWS = 10^6 proposals of a rejection
# call is below ACCEPT_MIN = 1e-4 (fewer than 100 accepted) for at least one observation: the posterior mass inside the box is then
# below 0.01%. sbi.samplers.rejection.accept_reject_sample is wrapped: its accept/reject function is counted (no random numbers are
# drawn and its result is returned unchanged, so a call that passes is bitwise identical to before); when the proposals first reach
# 10^6, the accepted count among exactly the first 10^6 is compared with 100, and a call that is not yet complete and below it raises
# sbi's LowAcceptanceError with the measured acceptance. If an observation has no accepted draw at that point and sbi's own
# zero-acceptance check stops the call there (max(100 x batch, 10^6) draws, no time limit), sbi raises as before (unchanged). Every
# rejection call's acceptance goes to MSBI_PARTB_ACCEPTLOG (one line per posterior call) and is aggregated into meta.json.
# ------------------------------------------------------------------------------------------------------------------------------
def install_acceptance_rule():
    from sbi.samplers.rejection import rejection
    if getattr(rejection.accept_reject_sample, "_partB_rule", False):
        return
    import inspect
    orig = rejection.accept_reject_sample
    sig = inspect.signature(orig)

    def accept_reject_sample(proposal, accept_reject_fn, num_samples, *args, **kw):
        import torch
        st = dict(proposed=0, acc=None, first=None)
        bound = sig.bind(proposal, accept_reject_fn, num_samples, *args, **kw)
        bound.apply_defaults()
        mbs, mst = bound.arguments["max_sampling_batch_size"], bound.arguments["max_sampling_time"]
        sbi_zero_limit = max(100 * mbs, 1_000_000) if mst is None else None       # sbi's own zero-acceptance stop (unchanged)

        def fn(theta):
            a = accept_reject_fn(theta)
            b = a.reshape(a.shape[0], -1)
            before, n = st["proposed"], b.shape[0]
            cnt = b.sum(0).to(torch.long)
            st["acc"] = cnt if st["acc"] is None else st["acc"] + cnt
            st["proposed"] = before + n
            if before < ACCEPT_DRAWS <= before + n:
                first = st["acc"] - cnt + b[:ACCEPT_DRAWS - before].sum(0).to(torch.long)
                st["first"] = first
                sbi_stops = sbi_zero_limit is not None and st["proposed"] >= sbi_zero_limit and bool((st["acc"] == 0).any())
                incomplete = int(st["acc"].min()) < num_samples
                if incomplete and not sbi_stops and int(first.min()) < ACCEPT_MIN * ACCEPT_DRAWS:
                    st["outcome"] = "below_1e-4_in_first_1e6"
                    rate = (first.double() / ACCEPT_DRAWS).tolist()
                    raise rejection.LowAcceptanceError(
                        f"Rejection sampling accepted {int(first.min())} of the first {ACCEPT_DRAWS} proposals (acceptance {min(rate):.3g} < "
                        f"{ACCEPT_MIN:g}) for at least one observation: posterior outside the prior box (Part B rule, user decision 29 Dec).",
                        acceptance_rate=rate, num_accepted=first.tolist(), num_drawn=ACCEPT_DRAWS, num_samples=num_samples, timed_out=False)
            return a

        outcome = "ok"
        try:
            return orig(proposal, fn, num_samples, *args, **kw)
        except Exception as e:                                     # noqa: BLE001
            outcome = st.get("outcome") or ("zero_accepted_sbi" if type(e).__name__ == "LowAcceptanceError" else f"error:{type(e).__name__}")
            raise
        finally:
            acc, prop = st["acc"], st["proposed"]
            r = dict(outcome=outcome, num_samples=int(num_samples), n_obs=0 if acc is None else int(acc.numel()), proposed=prop)
            if acc is not None and prop:
                r.update(accepted_min=int(acc.min()), acc_min=float(acc.min()) / prop)
            if st["first"] is not None:
                r.update(accepted_first_min=int(st["first"].min()), acc_first_min=float(st["first"].min()) / ACCEPT_DRAWS)
            if "acc_sub" in _STATE:
                _STATE["acc_sub"].append(r)
            else:
                _log_acceptance(None, r["n_obs"], [r])

    accept_reject_sample._partB_rule = True
    accept_reject_sample._orig = orig
    rejection.accept_reject_sample = accept_reject_sample


def _log_acceptance(found, n_obs, sub, cache_hit=None):
    """One line per posterior call: its case and call (None outside a profile case), the smallest acceptance over its rejection calls
    (members x row batches), their largest proposal count and the outcome."""
    if not os.environ.get(ENV_ACC):
        return
    case, call = (found[0], found[1]) if found else (None, None)
    if cache_hit is not None:
        r = dict(case=case, call=call, n_obs=n_obs, n_rejection_calls=0, outcome="cache_hit", acc_min=cache_hit.get("acceptance_min"),
                 proposed_max=cache_hit.get("proposals"))
    else:
        accs = [s.get("acc_first_min", s.get("acc_min")) for s in sub if s.get("proposed")]
        bad = [s["outcome"] for s in sub if s["outcome"] != "ok"]
        r = dict(case=case, call=call, n_obs=n_obs, n_rejection_calls=len(sub), outcome=bad[-1] if bad else "ok",
                 acc_min=min(accs) if accs else None, proposed_max=max((s["proposed"] for s in sub), default=0))
    with open(os.environ[ENV_ACC], "a") as fh:
        fh.write(json.dumps(r) + "\n")


def aggregate_acceptance(logfile):
    """meta.json: the rule, every posterior call (compact rows) and per field x N x summary x profile x call: calls, smallest acceptance,
    calls with acceptance < 1e-2, outcomes."""
    p = Path(logfile)
    recs = [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []
    cols = ["field", "N", "summary", "theta0_idx", "profile", "amp", "call", "n_obs", "n_rejection_calls", "acc_min", "proposed_max", "outcome"]
    rows, by = [], {}
    for r in recs:
        c = r["case"] or {}
        rows.append([c.get("field"), c.get("N"), c.get("summary"), c.get("theta0_idx"), c.get("profile"), c.get("amp"), r["call"] or "non-case",
                     r["n_obs"], r["n_rejection_calls"], r["acc_min"], r["proposed_max"], r["outcome"]])
        k = f"{c.get('field')}|{c.get('N')}|{c.get('summary')}|{c.get('profile')}|{r['call'] or 'non-case'}"
        d = by.setdefault(k, dict(field=c.get("field"), N=c.get("N"), summary=c.get("summary"), profile=c.get("profile"), call=r["call"] or "non-case",
                                  calls=0, acc_min=None, n_acc_below_1pct=0, outcomes={}))
        d["calls"] += 1
        d["outcomes"][r["outcome"]] = d["outcomes"].get(r["outcome"], 0) + 1
        if r["acc_min"] is not None:
            d["acc_min"] = r["acc_min"] if d["acc_min"] is None else min(d["acc_min"], r["acc_min"])
            d["n_acc_below_1pct"] += r["acc_min"] < 1e-2
    return dict(rule=dict(draws=ACCEPT_DRAWS, min_acceptance=ACCEPT_MIN, decided="2026-12-29 (user)"), n_calls=len(recs),
                by_cell_profile_call=list(by.values()), columns=cols, calls=rows)


def _log_failure(rec):
    _STATE["failures"].append(rec)
    tagk = "K-SPACE " if rec["profile"] in HK.NAMES else ""
    print(f"{tagk}SAMPLING FAILURE{' (cache hit)' if 'cache_hit' in rec else ''}: {rec['field']} N={rec['N']} {rec['summary']} profile {rec['profile']} "
          f"m={rec['amp']} theta0 #{rec['theta0_idx']} call {rec['call']} at {time.strftime('%Y-%m-%dT%H:%M:%S')}", flush=True)
    if os.environ.get(ENV_FAIL):
        with open(os.environ[ENV_FAIL], "a") as fh:
            fh.write(json.dumps(rec) + "\n")


def aggregate_hits(logfile):
    p = Path(logfile)
    recs = [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []
    return dict(n=len(recs), hits=recs)


def aggregate_failures(logfile):
    p = Path(logfile)
    recs = [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []
    by = {}
    for r in recs:
        k = f"{r['field']}|{r['N']}|{r['summary']}|{r['profile']}"
        d = by.setdefault(k, dict(field=r["field"], N=r["N"], summary=r["summary"], profile=r["profile"], cases=set(), calls=0))
        d["cases"].add((r["theta0_idx"], r["amp"]))
        d["calls"] += 1
        a = r.get("acceptance_min")
        if a is not None:
            d["acceptance_min"] = min(d.get("acceptance_min", a), a)
            d["acceptance_max"] = max(d.get("acceptance_max", a), a)
        d.setdefault("rules", {})
        d["rules"][str(r.get("rule"))] = d["rules"].get(str(r.get("rule")), 0) + 1
    return dict(records=recs, by_cell_profile=[dict(v, cases=len(v["cases"])) for v in by.values()])


# ------------------------------------------------------------------------------------------------------------------------------
# warnings: every warning of every process goes to one log (category, message, location), aggregated into meta.json
# ------------------------------------------------------------------------------------------------------------------------------
def capture_warnings(logfile):
    import warnings

    def show(message, category, filename, lineno, file=None, line=None):
        loc = str(filename).split("site-packages/")[-1].replace(str(ROOT) + "/", "")
        with open(logfile, "a") as fh:
            fh.write(json.dumps([category.__name__, str(message)[:300], f"{loc}:{lineno}"]) + "\n")
    warnings.simplefilter("always")
    warnings.showwarning = show


def aggregate_warnings(logfile):
    from collections import Counter
    p = Path(logfile)
    c = Counter(tuple(json.loads(l)) for l in p.read_text().splitlines() if l.strip()) if p.exists() else Counter()
    return [dict(category=k[0], message=k[1], location=k[2], count=n) for k, n in c.most_common()]


if os.environ.get(ENV_WARN):
    capture_warnings(os.environ[ENV_WARN])
if os.environ.get(ENV_ROOT) and not _STATE["installed"]:          # worker processes (spawn re-imports this module)
    _p, _k, _ = load_family(os.environ[ENV_ROOT], os.environ.get(ENV_FAM, "all"))
    install(_p, _k)


# ------------------------------------------------------------------------------------------------------------------------------
# sentinel: before each step, at one fixed seed, base and O1 summaries equal the frozen (m7-dev) values bitwise and every held-out profile differs
# ------------------------------------------------------------------------------------------------------------------------------
class SentinelError(RuntimeError):
    pass


SENTINEL_TAG = 9917
SENTINEL_RTOL = 1e-8                                                # every held-out profile must differ from base by more than this
SENTINEL_THETA = np.array([[0.0, 2.0], [0.2, 1.8], [-0.2, 2.2], [0.1, 2.1]])
CNN_MODEL = ROOT / "results" / "wp2cnn_norm" / "mps_seed0" / "model.pt"


def sentinel_cells(step, cfg):
    """(path, field, N, summary) per cell of the step: 'run_cell' (simulate._batch; WP1/WP2 and the CNN) or 'summaries_at' (M7)."""
    if step == "cnn":
        return [("cnn", "lognormal", 64, "cnn")]
    if step in ("m7", "mix"):
        return [("summaries_at", f, N, s) for f in cfg["fields"] for N in cfg["areas"] for s in cfg["summary_names"]]
    return [("run_cell", f, N, None) for f in cfg["fields"] for N in cfg["areas"]]


def sentinel_compute(cfg, cells, heldout=()):
    """{(field, N, summary, profile): summaries at SENTINEL_TAG} for base (None), O1 and the held-out profiles `heldout`, all at m = 1."""
    from msbi import m7
    names = [None, "O1"] + list(heldout)
    out = {}
    c = dict(cfg, batch=len(SENTINEL_THETA))
    for path, f, N, s in cells:
        if path == "summaries_at":
            for nm in names:
                out[(f, N, s, str(nm))] = m7.summaries_at(f, N, c, SENTINEL_THETA, SENTINEL_TAG, s, nm, 1.0)
        else:
            spec = simulate.CnnSpec(CNN_MODEL) if path == "cnn" else None
            sett = [(str(nm), (0.0, 2.0), nm, 1.0) for nm in names]
            arr = simulate.run_cell(f, N, c, 1, sett, n_sims=len(SENTINEL_THETA), seed_tag=SENTINEL_TAG, spec=spec)["arrays"]
            for k, v in arr.items():
                for i, nm in enumerate(names):
                    out[(f, N, k, str(nm))] = v[i]
    return out


def sentinel_check(ref, hooked, heldout):
    """Raise SentinelError unless base and O1 equal the reference bitwise and every held-out profile differs from base in every
    cell x summary (relative difference above SENTINEL_RTOL: a no-op hook's FFT round trip alone moves values by ~1e-16)."""
    problems, n = [], 0
    for (f, N, s, nm), v in hooked.items():
        n += 1
        if nm in heldout:
            if np.allclose(v, hooked[(f, N, s, "None")], rtol=SENTINEL_RTOL, atol=0.0):
                problems.append(f"{f} N={N} {s}: {nm} equals base within rtol {SENTINEL_RTOL:g} (hook inactive)")
        elif (f, N, s, nm) not in ref or not np.array_equal(v, ref[(f, N, s, nm)]):
            problems.append(f"{f} N={N} {s} {nm}: differs from the frozen value")
    missing = [h for h in heldout if not any(k[3] == h for k in hooked)]
    if not heldout or missing:
        problems.append(f"no held-out value computed for {missing or 'any profile'}")
    if problems:
        raise SentinelError("; ".join(problems))
    return n


def _sentinel_job(cfg, cells, heldout):                            # runs in a spawned worker: exercises the worker-side hook
    return sentinel_compute(cfg, cells, heldout)


def run_sentinel(step, cfg, ref):
    from concurrent.futures import ProcessPoolExecutor
    cells = sentinel_cells(step, cfg)
    names = list(_STATE["pix_names"]) + list(_STATE["ks_names"])
    try:
        n_in = sentinel_check(ref, sentinel_compute(cfg, cells, names), names)
        with ProcessPoolExecutor(max_workers=1) as ex:
            n_w = sentinel_check(ref, ex.submit(_sentinel_job, cfg, cells, names).result(), names)
    except SentinelError:
        raise
    except Exception as e:                                         # noqa: BLE001  any failure of the held-out path stops the run
        raise SentinelError(f"{type(e).__name__}: {e}") from e
    return dict(cells=len(cells), profiles=names, values_checked_in_process=n_in, values_checked_in_worker=n_w)


# ------------------------------------------------------------------------------------------------------------------------------
# 4. runs
# ------------------------------------------------------------------------------------------------------------------------------
def resolve_config(heldout_name, names, scale, suffix, step):
    cfg = yaml.safe_load((ROOT / "configs" / f"{heldout_name}.yaml").read_text())
    prof = []
    for p in cfg["profiles"]:
        prof += list(names) if p == "heldout" else [p]
    cfg["profiles"] = prof
    cfg["experiment"] = cfg["experiment"] + suffix
    if scale == "smoke":
        cfg.update(SMOKE[step])
    return cfg


def _git(*args):
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception as e:                                         # noqa: BLE001
        return f"unavailable: {e}"


def _call_main(module, argv):
    old = sys.argv
    sys.argv = argv
    try:
        module.main()
    finally:
        sys.argv = old


def run_step(step, cfg_path, cfg, suffix, scale):
    if step == "h1":
        import run_wp1
        _call_main(run_wp1, ["run_wp1.py", str(cfg_path)])
    elif step == "h2":
        import run_wp2
        _call_main(run_wp2, ["run_wp2.py", str(cfg_path)])
    elif step == "cnn":
        os.environ["M5_DIR"] = "wp2cnn_norm"
        import run_wp2_cnn
        run_wp2_cnn.CFG = cfg
        seeds = CNN_SEEDS[:1] if scale == "smoke" else CNN_SEEDS
        for s in seeds:
            _call_main(run_wp2_cnn, ["run_wp2_cnn.py", s, "--experiment", CNN_EXPERIMENT + suffix])
    elif step == "m7":
        import run_m7_dev
        _call_main(run_m7_dev, ["run_m7_dev.py", str(cfg_path)])
    elif step == "mix":
        import run_m7_mixture
        _call_main(run_m7_mixture, ["run_m7_mixture.py", str(cfg_path)])
    else:
        raise ValueError(step)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--heldout-root", default=str(ROOT))
    ap.add_argument("--families", default="all", choices=["all", "pixel"])
    ap.add_argument("--steps", nargs="*", default=["h1", "h2", "cnn", "m7", "mix"])
    ap.add_argument("--scale", default="full", choices=["full", "smoke"])
    ap.add_argument("--suffix", default="")
    a = ap.parse_args(argv)
    t0 = time.time()
    main_file = getattr(sys.modules["__main__"], "__file__", None)
    if main_file is None or Path(main_file).resolve() != Path(__file__).resolve():
        raise RuntimeError("run this file as a script: worker processes re-import the __main__ module to install the held-out simulator")
    if a.scale == "full":                                           # sec. 4.5: the frozen pipeline only
        src_diff = _git("diff", "m7-dev", "--name-only", "--", "src")
        if src_diff or _git("status", "--porcelain", "--untracked-files=no"):
            raise RuntimeError(f"full Part B needs a clean tree and src/ identical to tag m7-dev (src diff: {src_diff!r}); commit or revert first")
    if a.scale == "smoke" and Path(a.heldout_root).resolve() == ROOT.resolve():
        raise RuntimeError("--scale smoke is a code check on a stand-in root only; it never runs on the sealed family")
    pix, ks, seal = load_family(a.heldout_root, a.families)       # 1-2: raises before anything is written
    names = heldout_names(pix, ks)
    cfgs = {(step, ho): resolve_config(ho, names, a.scale, a.suffix, step) for step in a.steps for _, ho in CONFIGS[step]}
    # frozen reference values for the sentinel, computed BEFORE the hook exists (src/ equals tag m7-dev; enforced above at full scale)
    refs = {k: sentinel_compute(c, sentinel_cells(k[0], c)) for k, c in cfgs.items()}
    os.environ[ENV_ROOT], os.environ[ENV_FAM] = str(Path(a.heldout_root).resolve()), a.families
    install(pix, ks)
    head = _git("rev-parse", "HEAD")
    meta = dict(commit=head, tags_at_head=_git("tag", "--points-at", "HEAD").split(), m7_dev_commit=_git("rev-list", "-n", "1", "m7-dev"),
                diff_vs_m7_dev=_git("diff", "m7-dev", "--stat", "--", "configs", "src", "scripts"), git_status=_git("status", "--porcelain"),
                heldout_root=str(Path(a.heldout_root).resolve()), seal={k: v for k, v in seal.items()}, families=a.families, profiles=names,
                pixel_spec=pix, kspace_spec=ks, amplitude_free_profiles=AMPLITUDE_FREE, scale=a.scale, suffix=a.suffix, steps={}, sentinel={})
    rid = f"partB-{hashlib.sha256(json.dumps([head, a.scale, a.suffix, a.families, names], sort_keys=True).encode()).hexdigest()[:8]}"
    d = ROOT / "results" / ("m7partB" + a.suffix) / rid
    (d / "configs").mkdir(parents=True, exist_ok=True)
    wlog, flog, hlog, cdir = d / "warnings.jsonl", d / "sampling_failures.jsonl", d / "cache_hits.jsonl", d / "failure_cache"
    alog = d / "acceptance.jsonl"
    for x in (wlog, flog, hlog, alog):
        x.unlink(missing_ok=True)
    if cdir.exists():
        import shutil
        shutil.rmtree(cdir)
    os.environ[ENV_WARN], os.environ[ENV_FAIL], os.environ[ENV_CACHE], os.environ[ENV_HITS] = str(wlog), str(flog), str(cdir), str(hlog)
    os.environ[ENV_ACC] = str(alog)
    capture_warnings(wlog)

    def save():
        meta["warnings"] = aggregate_warnings(wlog)
        meta["sampling_failures"] = aggregate_failures(flog)
        meta["failure_cache_hits"] = aggregate_hits(hlog)
        meta["acceptance"] = aggregate_acceptance(alog)
        (d / "meta.json").write_text(json.dumps(meta, indent=2))
    for step in a.steps:
        ts = time.time()
        for _, ho in CONFIGS[step]:
            cfg = cfgs[(step, ho)]
            try:
                meta["sentinel"][f"{step}:{ho}"] = dict(ok=True, **run_sentinel(step, cfg, refs[(step, ho)]))
            except SentinelError as e:
                meta["sentinel"][f"{step}:{ho}"] = dict(ok=False, error=str(e))
                save()
                raise
            save()
            p = d / "configs" / f"{step}_{ho}.yaml"
            p.write_text(yaml.safe_dump(cfg, sort_keys=False))
            print(f"[{time.time() - t0:6.0f} s] {step}: {ho} -> experiment {cfg['experiment']}, profiles {cfg['profiles']}", flush=True)
            run_step(step, p, cfg, a.suffix, a.scale)
        meta["steps"][step] = dict(wall_s=round(time.time() - ts, 1))
        save()
    meta["wall_s"] = round(time.time() - t0, 1)
    save()
    print(f"Part B done in {time.time() - t0:.0f} s -> {d}", flush=True)
    return d


if __name__ == "__main__":
    main()
