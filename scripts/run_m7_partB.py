"""M7 Part B driver (docs/M7_protocol_DRAFT.md sec. 4.3-4.5): the frozen Part A pipeline, run once on the sealed held-out family.

Usage:
    python scripts/run_m7_partB.py [--heldout-root DIR] [--families all|pixel] [--steps h1 h2 cnn m7 mix] [--scale full|smoke] [--suffix S]

Order of operations (nothing below is reordered):
  1. Seal check. Both sealed files are hashed and compared with configs/heldout.sha256 BEFORE anything parses them; a mismatch or a
     missing entry raises heldout.SealError and nothing is written.
  2. Parse. The pixel family through heldout.load_sealed_pixel_spec (the only entry point for the sealed pixel file); with
     --families all, the k-space file through heldout.load_kspace_spec with its recorded hash.
  3. Held-out alternative simulator, installed at run time (src/ is frozen at tag m7-dev and is not changed):
       * pixel family: the profile name "HPIX" leaves the Gaussian spectrum unchanged and routes every map simulated under that
         profile through the sealed pixel operators (heldout.apply_pixel_operators) before the summary (PS, l1, peaks or the CNN).
         The decision is taken from the calling frame (simulate._batch's `prof`, m7.summaries_at's `profile`), so the base
         simulator and every development profile are untouched (tested to be bitwise identical). The random numbers of the
         operators (artifact positions) are seeded by a hash of the map itself: paired runs share them, as the profiles' paired
         runs share the Gaussian seeds.
       * k-space families: their profile forms are in the sealed file and are NOT implemented (heldout.py). Using one raises
         NotImplementedError naming it; implementing them after opening the file is a user decision.
       * amplitude: the pixel family has no amplitude; the configs' amplitude grid is kept unchanged, so the m values give
         identical maps (WP1/WP2) or independent template replicates of the same observations (M7). Reported, not altered.
     The hook is installed in this process and, through the MSBI_HELDOUT_ROOT environment variable and the spawn re-import of
     this module, in every worker process (it re-verifies the seal there).
  4. Runs, each with a held-out copy of its Part A config (configs/*_heldout.yaml: experiment name and profile source changed only;
     "heldout" is replaced by the family's profile names): H1 run_wp1.py (wp1, wp1c, wp1pq); H2 run_wp2.py and run_wp2_cnn.py
     (4 CNN seeds, M5_DIR=wp2cnn_norm); remedies run_m7_dev.py and run_m7_mixture.py. Frozen NPEs only; nothing is trained.
  5. results/m7partB/<run_id>/meta.json: commit, tags at HEAD, `git diff m7-dev --stat`, seal hashes, profile names, per-step wall
     times and the resolved configs. The verdicts are printed by scripts/m7_partB_verdicts.py.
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

SEAL_REL, KS_REL, PIX_REL = "configs/heldout.sha256", "configs/heldout.yaml", "configs/heldout_pixel.yaml"
PIXEL_PROFILE = "HPIX"
ENV_ROOT, ENV_FAM = "MSBI_HELDOUT_ROOT", "MSBI_HELDOUT_FAMILIES"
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
    "h2": dict(areas=[64], fields=["gaussian"], summary_names=["ps"], n_theta0=1, amplitudes=[1.0], K=[1, 5, 25], n_fid=75, n_alt=50, n_truth=25, n_forward=32,
               S_truth=50, S_direct=50, processes=1),            # run_cell_m4 simulates in batches of 25: sizes are multiples of 25
    "cnn": dict(n_theta0=1, amplitudes=[1.0], K=[1, 5, 25], n_fid=75, n_alt=50, n_truth=25, n_forward=32, S_truth=50, S_direct=50),
    "m7": dict(areas=[64], fields=["gaussian"], summary_names=["ps"], n_real=2, n_a1_prior=4, n_d2_real=3, S=200, n_sigma_maps=10, amplitudes=[0.5, 2.0],
               d2_truths=[[0.0, 0.5], [0.0, 3.5]], processes=1),
}
SMOKE["mix"] = SMOKE["m7"]

_STATE = {"pix": None, "pix_names": set(), "ks_names": set(), "installed": False}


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
    """(pixel spec, k-space profile names, seal). The seal check of BOTH files precedes any parse."""
    root = Path(root)
    seal = verify_seals(root)
    pix = heldout.load_sealed_pixel_spec(root)
    ks = []
    if families == "all":
        ks = [str(f["name"]) for f in heldout.load_kspace_spec(root / KS_REL, seal[KS_REL])["families"]]
    elif families != "pixel":
        raise ValueError(f"families must be 'all' or 'pixel', not {families!r}")
    return pix, ks, seal


# ------------------------------------------------------------------------------------------------------------------------------
# 3. held-out alternative simulator (run-time hook; src/ unchanged)
# ------------------------------------------------------------------------------------------------------------------------------
def _caller_profile():
    """The profile name of the simulation that is calling the summary: simulate._batch's `prof` or m7.summaries_at's `profile`;
    None for the base simulator (simulate._prior_batch, calibration) and for any other caller."""
    f = sys._getframe(2)
    for _ in range(8):
        if f is None:
            return None
        co = f.f_code
        if co.co_name == "_batch" and co.co_filename.endswith("simulate.py"):
            return f.f_locals.get("prof")
        if co.co_name == "summaries_at" and co.co_filename.endswith("m7.py"):
            return f.f_locals.get("profile")
        if co.co_name in ("_prior_batch", "calibrate_spec"):
            return None
        f = f.f_back
    return None


def apply_pixel(maps):
    """The sealed pixel operators on real maps (..., N, N); the operators' random numbers are seeded by a hash of the maps."""
    x = np.ascontiguousarray(np.asarray(maps, dtype=float))
    seed = int.from_bytes(hashlib.sha256(x.tobytes()).digest()[:8], "little")
    return heldout.apply_pixel_operators(x, _STATE["pix"], np.random.default_rng(seed))


def install(pix_spec, ks_names=()):
    """Patch simulate._profile, summaries.summarize and CnnSpec.fn (idempotent)."""
    _STATE.update(pix=pix_spec, pix_names={PIXEL_PROFILE}, ks_names=set(ks_names))
    if _STATE["installed"]:
        return
    orig_profile, orig_summarize, orig_fn = simulate._profile, summaries.summarize, simulate.CnnSpec.fn

    def _profile(name, *a, **k):
        if name in _STATE["pix_names"]:
            return None                                   # spectrum unchanged; the maps go through the pixel operators
        if name in _STATE["ks_names"]:
            raise NotImplementedError(f"held-out k-space profile {name!r}: its form is in the sealed file and is not implemented "
                                      "(heldout.py); implementing it after opening the file is a user decision")
        return orig_profile(name, *a, **k)

    def _summarize(xk, grid, spec):
        if _caller_profile() in _STATE["pix_names"]:
            N = xk.shape[-2]
            xk = sfft.rfft2(apply_pixel(sfft.irfft2(xk, s=(N, N))))
        return orig_summarize(xk, grid, spec)

    def _fn(self, maps):
        if _caller_profile() in _STATE["pix_names"]:
            maps = apply_pixel(maps).astype(np.asarray(maps).dtype)
        return orig_fn(self, maps)

    simulate._profile, summaries.summarize, simulate.CnnSpec.fn = _profile, _summarize, _fn
    _STATE["installed"] = True


if os.environ.get(ENV_ROOT) and not _STATE["installed"]:          # worker processes (spawn re-imports this module)
    _p, _k, _ = load_family(os.environ[ENV_ROOT], os.environ.get(ENV_FAM, "all"))
    install(_p, _k)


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
    pix, ks, seal = load_family(a.heldout_root, a.families)       # 1-2: raises before anything is written
    names = [PIXEL_PROFILE] + ks
    os.environ[ENV_ROOT], os.environ[ENV_FAM] = str(Path(a.heldout_root).resolve()), a.families
    install(pix, ks)
    head = _git("rev-parse", "HEAD")
    meta = dict(commit=head, tags_at_head=_git("tag", "--points-at", "HEAD").split(), m7_dev_commit=_git("rev-list", "-n", "1", "m7-dev"),
                diff_vs_m7_dev=_git("diff", "m7-dev", "--stat", "--", "configs", "src", "scripts"), git_status=_git("status", "--porcelain"),
                heldout_root=str(Path(a.heldout_root).resolve()), seal={k: v for k, v in seal.items()}, families=a.families, profiles=names,
                pixel_operators=pix["operators"], scale=a.scale, suffix=a.suffix, steps={})
    rid = f"partB-{hashlib.sha256(json.dumps([head, a.scale, a.suffix, a.families, names], sort_keys=True).encode()).hexdigest()[:8]}"
    d = ROOT / "results" / ("m7partB" + a.suffix) / rid
    (d / "configs").mkdir(parents=True, exist_ok=True)
    for step in a.steps:
        ts = time.time()
        for _, ho in CONFIGS[step]:
            cfg = resolve_config(ho, names, a.scale, a.suffix, step)
            p = d / "configs" / f"{step}_{ho}.yaml"
            p.write_text(yaml.safe_dump(cfg, sort_keys=False))
            print(f"[{time.time() - t0:6.0f} s] {step}: {ho} -> experiment {cfg['experiment']}, profiles {cfg['profiles']}", flush=True)
            run_step(step, p, cfg, a.suffix, a.scale)
        meta["steps"][step] = dict(wall_s=round(time.time() - ts, 1))
        (d / "meta.json").write_text(json.dumps(meta, indent=2))
    meta["wall_s"] = round(time.time() - t0, 1)
    (d / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Part B done in {time.time() - t0:.0f} s -> {d}", flush=True)
    return d


if __name__ == "__main__":
    main()
