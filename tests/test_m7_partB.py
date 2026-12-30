"""M7 Part B driver and verdict script, tested on a SYNTHETIC STAND-IN held-out family (tests/fixtures/partB_*_standin.yaml: the
transcription's structure and text with other numbers, copied into a temporary root with its own seal list). The transcribed forms are
tested from the constants in scripts/heldout_kspace.py and scripts/heldout_pixel.py (TRANSCRIPTION). No test here opens, parses or
hashes configs/heldout.yaml or configs/heldout_pixel.yaml. Held-out maps are simulated only in the unit tests and the sentinel test
below (pass/fail; no summary value is printed)."""
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
FIX = Path(__file__).parent / "fixtures"

import m7_partB_verdicts as V  # noqa: E402
import run_m7_partB as P  # noqa: E402
import heldout_kspace as HK  # noqa: E402
import heldout_pixel as HX  # noqa: E402
from msbi import heldout, m7, simulate, summaries  # noqa: E402


def _standin_root(tmp_path, corrupt=None):
    r = tmp_path / "standin"
    (r / "configs").mkdir(parents=True)
    shutil.copy(FIX / "partB_kspace_standin.yaml", r / P.KS_REL)
    shutil.copy(FIX / "partB_pixel_standin.yaml", r / P.PIX_REL)
    lines = []
    for rel in (P.KS_REL, P.PIX_REL):
        h = hashlib.sha256((r / rel).read_bytes()).hexdigest()
        lines.append(f"{'0' * 64 if rel == corrupt else h}  {rel}")
    (r / P.SEAL_REL).write_text("\n".join(lines) + "\n")
    assert r.resolve() != ROOT.resolve()
    return r


@pytest.fixture
def hooked():
    """Install the held-out hook for one test and restore the frozen functions afterwards."""
    from sbi.samplers.rejection import rejection
    saved = (simulate._profile, summaries.summarize, simulate.CnnSpec.fn, dict(P._STATE), rejection.accept_reject_sample)
    yield
    simulate._profile, summaries.summarize, simulate.CnnSpec.fn = saved[:3]
    rejection.accept_reject_sample = saved[4]
    P._STATE.clear()
    P._STATE.update(saved[3])


@pytest.mark.parametrize("which", [P.KS_REL, P.PIX_REL])
def test_wrong_hash_aborts_before_any_parse(tmp_path, monkeypatch, which):
    root = _standin_root(tmp_path, corrupt=which)
    for mod in (heldout, HK, HX):
        monkeypatch.setattr(mod.yaml, "safe_load", lambda *a, **k: pytest.fail("a sealed file was parsed before the seal check"))
    with pytest.raises(heldout.SealError):
        P.load_family(root, "all")
    with pytest.raises(heldout.SealError):
        P.load_family(root, "pixel")                     # the pixel-only run still checks both files


def test_missing_seal_entry_aborts(tmp_path):
    root = _standin_root(tmp_path)
    (root / P.SEAL_REL).write_text((root / P.SEAL_REL).read_text().splitlines()[1] + "\n")
    with pytest.raises(heldout.SealError):
        P.verify_seals(root)


def test_driver_script_aborts_on_a_wrong_hash_and_writes_nothing(tmp_path):
    root = _standin_root(tmp_path, corrupt=P.PIX_REL)
    suffix = "_standin_pytest_badseal"
    out = ROOT / "results" / ("m7partB" + suffix)
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_m7_partB.py"), "--heldout-root", str(root), "--scale", "smoke", "--suffix", suffix,
                        "--steps", "h1"], capture_output=True, text=True, timeout=300)
    assert r.returncode != 0 and "SealError" in r.stderr
    assert not out.exists() and not (ROOT / "results" / ("wp1_ho" + suffix)).exists()


def test_both_families_are_parsed_after_the_seal_check_and_a_standin_is_refused_as_the_real_data(tmp_path, hooked):
    root = _standin_root(tmp_path)
    pix, ks, seal = P.load_family(root, "all")
    assert P.heldout_names(pix, ks) == ["pixel_window", "sparse_artifacts", "H-osc", "H-lowk", "H-floor"] and set(seal) == {P.KS_REL, P.PIX_REL}
    assert P.load_family(root, "pixel")[1] is None
    with pytest.raises(ValueError, match="differ from the transcription"):
        HX.load(root / P.PIX_REL, require_transcription=True)
    with pytest.raises(ValueError, match="differ from the transcription"):
        HK.load(root / P.KS_REL, require_transcription=True)
    bad = tmp_path / "bad.yaml"                                              # a changed formula string is refused even for a stand-in
    bad.write_text((root / P.KS_REL).read_text().replace("sin(2*pi*ln(k)/P_osc + phi)", "cos(2*pi*ln(k)/P_osc + phi)"))
    with pytest.raises(ValueError, match="transcribed text"):
        HK.load(bad, require_transcription=False)


def test_smoke_scale_is_refused_at_the_real_root():
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_m7_partB.py"), "--scale", "smoke", "--steps", "h1", "--suffix", "_never"],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode != 0 and "stand-in root only" in r.stderr
    assert not (ROOT / "results" / "m7partB_never").exists()


def test_hook_leaves_base_and_dev_profiles_bitwise_unchanged_and_alters_only_the_heldout_profile(tmp_path, hooked):
    cfg = yaml.safe_load((ROOT / "configs" / "m7_dev.yaml").read_text())
    th = np.array([[0.1, 2.0], [-0.2, 1.8], [0.0, 2.2]])
    calls = [(f, p) for f in ("gaussian", "lognormal") for p in (None, "S1", "O1")]
    before = {c: m7.summaries_at(c[0], 64, cfg, th, 7, "ps", c[1], 1.0) for c in calls}
    wcfg = yaml.safe_load((ROOT / "configs" / "wp1_lognormal.yaml").read_text()) | {"n_sims": 16, "batch": 8, "calib_maps": 8}
    sett = [("fid", (0.0, 2.0), None), ("s1", (0.0, 2.0), "S1"), ("hp", (0.0, 2.0), "pixel_window"), ("ha", (0.0, 2.0), "sparse_artifacts")]
    run_before = simulate.run_cell("lognormal", 64, wcfg, 1, sett[:2], seed_tag=3)["arrays"]
    pix, ks, _ = P.load_family(_standin_root(tmp_path), "pixel")
    P.install(pix, ks)
    for c in calls:
        assert np.array_equal(m7.summaries_at(c[0], 64, cfg, th, 7, "ps", c[1], 1.0), before[c]), c
    hp = m7.summaries_at("gaussian", 64, cfg, th, 7, "ps", "pixel_window", 1.0)
    assert np.array_equal(hp, m7.summaries_at("gaussian", 64, cfg, th, 7, "ps", "pixel_window", 2.0))     # deterministic; no amplitude
    ratio = (hp - before[("gaussian", None)]).mean(0)                                                      # log PS: the window suppresses high k
    assert ratio[-1] < ratio[0] - 0.5 and abs(ratio[0]) < 0.2
    run_after = simulate.run_cell("lognormal", 64, wcfg, 1, sett, seed_tag=3)["arrays"]
    for k in run_before:
        assert np.array_equal(run_after[k][:2], run_before[k]), k                                         # fid and S1 unchanged
        assert not np.allclose(run_after[k][2], run_after[k][0]), k                                       # pixel families altered
        assert not np.allclose(run_after[k][3], run_after[k][0]), k
    base = simulate.prior_summaries("gaussian", 64, cfg, th, 7)["ps"]                                     # base path never touched
    assert np.allclose(np.log(base), before[("gaussian", None)])


def test_rules_quote_the_registered_doc_rows():
    doc = (ROOT / "docs" / "M7_protocol_DRAFT.md").read_text()
    sec = doc[doc.index("**4.4 Decision thresholds"):doc.index("*Design note (user decision, 28 Dec 2026)")]
    for row, quote in V.RULES.items():
        assert quote in sec, row
        assert f"| {row} |" in sec or f"| **{row}**" in sec, row
    assert V.REQ130 == 130 and V.REQ280 == 280 and V.H2_PASS == 0.25 and V.H2_FAIL == 0.5 and V.COV_TOL == 0.03


DEV_VERDICTS = ["Branch A STANDS", "clause FALSIFIED", "area clause does NOT fail", "map (b) PASS", "map (b) PASS", "NOT MET (K: 1 not met, 5 not met, 25 not met)",
                "expectation HOLDS (no method meets 0.25)", "MET at every K", "UNDEFINED (no genuine first-order failures)", "PASS", "PASS", "PASS", "PASS"]


def test_verdicts_reproduce_the_dev_verdicts_from_the_dev_csvs():
    # The registered dev outcomes (CLAUDE.md 3b, 3e/3f D1-D2, 3k and the sec. 4.4 development column).
    assert list(V.verdict_table(V.dev_tables()).verdict) == DEV_VERDICTS


@pytest.mark.skipif(not (ROOT / "results" / "m7dev").exists() or not (ROOT / "results" / "wp2inf").exists(), reason="dev runs not present")
# 6 l1 rows of the H2 flag table have n_fail = 0 (CLAUDE.md 3f: l1 has none); hit rate undefined by design; the flag verdict reads paired rows only.
@pytest.mark.filterwarnings("ignore:All-NaN slice encountered:RuntimeWarning")
def test_the_heldout_computation_reproduces_the_dev_csvs_from_the_raw_dev_runs():
    raw = {**V.h1_tables("wp1", "wp1c", V.DEV_PROFILES_H1), **V.h2_tables("wp2inf"), **V.cnn_tables("m5fix_cnninf"), **V.remedy_tables("m7dev")}
    a, b = V.verdict_table(V.dev_tables()), V.verdict_table(raw)
    assert list(a.verdict) == list(b.verdict) == DEV_VERDICTS
    same = (a.statistic == b.statistic).to_numpy()
    assert same.sum() >= len(a) - 1, list(a.statistic[~same])                 # one statistic differs by the CSV's 4-decimal rounding (-0.9015)


NEED = [ROOT / "results" / d for d in ("wp2npe2", "m7npe3x", "wp2cnn_norm", "m7dev")]


@pytest.mark.skipif(not all(p.exists() for p in NEED), reason="frozen NPEs / CNNs not present")
# Smoke sizes (a handful of maps per cell) leave some bootstrap tables empty, so numpy warns "Mean of empty slice" while the
# stand-in verdicts are computed. Only that warning is silenced, and only here; the full-scale run records every warning in meta.json.
@pytest.mark.filterwarnings("ignore:Mean of empty slice:RuntimeWarning")
@pytest.mark.filterwarnings("ignore:All-NaN slice encountered:RuntimeWarning")   # smoke sizes: flag subsets with no failures
def test_end_to_end_on_the_standin(tmp_path):
    root = _standin_root(tmp_path)
    suffix = "_standin_pytest"
    exps = [e + suffix for e in ("wp1_ho", "wp1c_ho", "wp1pq_ho", "wp2inf_ho", P.CNN_EXPERIMENT, "m7dev_ho", "m7partB")]
    try:
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_m7_partB.py"), "--heldout-root", str(root), "--families", "pixel", "--scale", "smoke",
                            "--suffix", suffix], capture_output=True, text=True, timeout=1200)
        assert r.returncode == 0, r.stderr[-3000:]
        assert "FAILED" not in r.stdout, r.stdout[-3000:]
        meta = json.loads(next((ROOT / "results" / ("m7partB" + suffix)).glob("*/meta.json")).read_text())
        assert meta["profiles"] == P.PIXEL_PROFILES and meta["commit"] and "m7_dev_commit" in meta and set(meta["steps"]) == {"h1", "h2", "cnn", "m7", "mix"}
        assert meta["seal"][P.PIX_REL] == hashlib.sha256((root / P.PIX_REL).read_bytes()).hexdigest()
        assert meta["sentinel"] and all(v["ok"] and v["values_checked_in_worker"] > 0 for v in meta["sentinel"].values()), meta["sentinel"]
        assert isinstance(meta["warnings"], list) and meta["amplitude_free_profiles"] == P.PIXEL_PROFILES
        assert "by_cell_profile" in meta["sampling_failures"]
        for e in exps[:-1]:
            assert list((ROOT / "results" / e).glob("*/meta.json")), e
        held, missing = V.heldout_tables(suffix)
        assert not missing, missing
        ho = V.verdict_table(held)
        assert len(ho) == len(V.ROWS) and not ho.verdict.str.startswith("ERROR").any(), ho[ho.verdict.str.startswith("ERROR")].statistic.tolist()
        # the held-out profile was really simulated: D1 under the pixel families differs from matched A1 (the stand-in window is strong)
        assert held["residual"].n_groups.iloc[0] > 0
    finally:
        for e in exps:
            shutil.rmtree(ROOT / "results" / e, ignore_errors=True)
        for d in (ROOT / "results" / "m7mix").glob("*"):
            c = d / "config.yaml"
            if c.exists() and yaml.safe_load(c.read_text()).get("experiment") == "m7dev_ho" + suffix:
                shutil.rmtree(d)


# ---------------------------------------------------------------------------------------------------------------------------------
# pre-opening fixes (29 Dec): NaN means UNDEFINED, raw non-finite propagation, amplitude-free dedupe, hook sentinel
# ---------------------------------------------------------------------------------------------------------------------------------
REMEDY_ROWS = ["v_resid", "v_pstar", "v_widen", "v_mix"]


def _verdict(tables, check):
    vt = V.verdict_table(tables)
    return vt.set_index("check").verdict[check]


@pytest.mark.parametrize("table,col,check", [("residual", "residual", "v_resid"), ("residual", "floor", "v_resid"), ("pstar", "pstar", "v_pstar"),
                                             ("pstar", "gain", "v_pstar"), ("pstar_all_K5", "gain", "v_pstar"), ("pstar_all_K5", "harm", "v_pstar"),
                                             ("widen_cases", "diff", "v_widen"), ("widen_cases", "hi", "v_widen"), ("widen_pooled", "lo", "v_widen"),
                                             ("mix50", "value", "v_mix")])
@pytest.mark.parametrize("where", ["first", "last"])
def test_nan_in_any_remedy_table_gives_undefined_never_pass(table, col, check, where):
    t = V.dev_tables()
    assert _verdict(t, check) == "PASS"
    d = t[table].copy().reset_index(drop=True)
    i = 0 if where == "first" else len(d) - 2 if table == "mix50" else len(d) - 1       # mix50's last row is the derived worst case
    if table == "residual":
        i = int(np.flatnonzero(d.min_initial_bias == V.RESID_MIN_BIAS)[0])
    d.loc[i, col] = np.nan
    t[table] = d
    v = _verdict(t, check)
    assert v.startswith("UNDEFINED") and "non-finite" in v, (table, col, where, v)


def test_a_nan_placed_second_in_the_coverage_list_is_caught():
    t = V.dev_tables()
    m = t["mix50"].copy()
    m.loc[m.item == V.MIX_COV[1], "value"] = np.nan                               # second coverage error; the stored worst row stays finite
    t["mix50"] = m
    assert np.isfinite(m.set_index("item").value["max |coverage error| over pi and level"])
    assert _verdict(t, "v_mix") == "UNDEFINED (1 non-finite values)"


def test_raw_nonfinite_inputs_make_their_rows_undefined():
    t = V.dev_tables()
    t["raw_nf_m7"], t["raw_nf_h2"] = 3, 0
    vt = V.verdict_table(t).set_index("check")
    for c in ("v_resid", "v_pstar", "v_widen"):
        assert vt.verdict[c] == "UNDEFINED (3 non-finite inputs)"
    assert vt.verdict["v_mix"] == "PASS" and vt.verdict["v_h2_acc"] == "map (b) PASS"


def test_half_step_gamma2_is_counted_apart_as_by_design():
    rep = V.nonfinite_report(V.dev_tables())
    assert rep["geometry"] == 0 and rep["geometry: gamma2_h2, by design (N > 128)"] == 60


def _m4_like():
    import pandas as pd
    rows = []
    for prof, amps in (("pixel_window", (0.5, 1.0, 2.0)), ("O1", (1.0, 2.0))):
        for a in amps:
            for K in (1, 5):
                for meth in ("direct", "infl_b"):
                    base = 0.1 * K + (0.3 if meth == "direct" else 0.0)
                    rows.append(dict(field="gaussian", N=64, summary="ps", theta0_idx=0, profile=prof, amp=a, design="paired", K=K, method=meth,
                                     bhat_lnA=base + (a if prof == "O1" else 0.0), bhat_n=-base, included=True))
    return pd.DataFrame(rows)


def test_amplitude_free_copies_are_deduplicated_to_m_1():
    t = _m4_like()
    out = V.dedupe_amplitude_free(t, ["pixel_window"])
    assert set(out[out.profile == "pixel_window"].amp) == {1.0} and len(out[out.profile == "pixel_window"]) == 4
    assert out[out.profile == "O1"].equals(t[t.profile == "O1"].reset_index(drop=True).iloc[:0].pipe(lambda e: out[out.profile == "O1"])) and len(out[out.profile == "O1"]) == 8
    assert V.dedupe_amplitude_free(t, []).equals(t)


def test_amplitude_free_copies_that_differ_abort():
    t = _m4_like()
    t.loc[(t.profile == "pixel_window") & (t.amp == 2.0) & (t.K == 5) & (t.method == "infl_b"), "bhat_n"] += 1e-15      # one ulp-scale change
    with pytest.raises(V.AmplitudeCopyError):
        V.dedupe_amplitude_free(t, ["pixel_window"])
    t = _m4_like()
    with pytest.raises(V.AmplitudeCopyError):
        V.dedupe_amplitude_free(t[~((t.profile == "pixel_window") & (t.amp == 1.0))], ["pixel_window"])                       # m = 1.0 missing
    t = _m4_like()
    with pytest.raises(V.AmplitudeCopyError):
        V.dedupe_amplitude_free(t.drop(index=t[(t.profile == "pixel_window") & (t.amp == 0.5)].index[:1]), ["pixel_window"])  # a case missing at one m


def _sentinel_cfg():
    cfg = yaml.safe_load((ROOT / "configs" / "m7_dev.yaml").read_text())
    return dict(cfg, fields=["gaussian", "lognormal"], areas=[64], summary_names=["ps", "l1"])


def test_sentinel_passes_with_the_hook_and_aborts_when_it_is_disabled(tmp_path, hooked):
    cfg = _sentinel_cfg()
    cells = P.sentinel_cells("m7", cfg)
    ref = P.sentinel_compute(cfg, cells)                                          # frozen values, no hook
    with pytest.raises(P.SentinelError):                                          # hook absent: no held-out profile installed
        P.run_sentinel("m7", cfg, ref)
    pix, ks, _ = P.load_family(_standin_root(tmp_path), "all")
    P.install(pix, ks)
    names = P.heldout_names(pix, ks)
    assert P.sentinel_check(ref, P.sentinel_compute(cfg, cells, names), names) == 2 * 2 * 7    # 2 fields x 2 summaries x (base, O1, 5 held-out)
    P.install({**pix, "families": {**pix["families"], "pixel_window": {**pix["families"]["pixel_window"], "sigma_pixels": 0.0}}}, ks)
    with pytest.raises(P.SentinelError, match="pixel_window equals base"):          # pixel_window disabled (sigma 0: identity)
        P.sentinel_check(ref, P.sentinel_compute(cfg, cells, names), names)
    ks0 = {**ks, "profiles": {**ks["profiles"], "H-floor": {**ks["profiles"]["H-floor"], "base_amplitude": {"c": 0.0}}}}
    P.install(pix, ks0)
    with pytest.raises(P.SentinelError, match="H-floor equals base"):                # a k-space form disabled (c = 0)
        P.sentinel_check(ref, P.sentinel_compute(cfg, cells, names), names)
    P.install(pix, ks)
    bad = dict(ref)
    k = next(iter(bad))
    bad[k] = bad[k] + 1e-12                                                       # a frozen value that is not reproduced bitwise
    with pytest.raises(P.SentinelError, match="differs from the frozen value"):
        P.sentinel_check(bad, P.sentinel_compute(cfg, cells, names), names)


# ---------------------------------------------------------------------------------------------------------------------------------
# transcription of the opened sealed files (29 Dec 2026): unit tests from the quoted formulas, constants from TRANSCRIPTION
# ---------------------------------------------------------------------------------------------------------------------------------
T_K, T_P = HK.TRANSCRIPTION, HX.TRANSCRIPTION


def test_transcribed_constants():
    assert T_K["amplitude_multipliers"] == [0.25, 0.5, 1.0, 1.5, 2.0]
    pr = T_K["profiles"]
    assert (pr["H-osc"]["base_amplitude"], pr["H-osc"]["constants"]) == ({"a": 0.05}, {"P_osc": 2.0, "phi": 0.0})
    assert (pr["H-lowk"]["base_amplitude"], pr["H-lowk"]["constants"]) == ({"a": 0.10}, {"kb": 0.3, "p": 2})
    assert (pr["H-floor"]["base_amplitude"], pr["H-floor"]["constants"]) == ({"c": 0.01}, {})
    assert T_P["families"] == {"pixel_window": {"operation": "gaussian_smoothing", "sigma_pixels": 0.75},
                               "sparse_artifacts": {"fraction_of_pixels": 0.005, "value_field_std": 5.0, "seed": 20261223}}


# Spot values by hand from the quoted formulas, at multiplier 1 (a = 0.05 / 0.10, c = 0.01):
#   H-osc  ln(1 + a sin(2 pi ln k / 2)): k = e^0.5 -> sin(pi/2) = 1 -> ln 1.05; k = 1 -> sin 0 = 0 -> 0; k = e^1.5 -> sin(3 pi/2) = -1 -> ln 0.95
#   H-lowk ln(1 - a (1 - x/(1+x))), x = (k/0.3)^2: k = 0.3 -> x = 1 -> ln(1 - 0.1 * 0.5) = ln 0.95; k = 0.6 -> x = 4 -> ln(1 - 0.1 * 0.2) = ln 0.98;
#          k = 0.15 -> x = 0.25 -> ln(1 - 0.1 * 0.8) = ln 0.92
#   H-floor ln(1 + 0.01 k^2): k = 1 -> ln 1.01; k = 5 -> ln 1.25; k = 10 -> ln 2
SPOTS = {"H-osc": [(np.exp(0.5), np.log(1.05)), (1.0, 0.0), (np.exp(1.5), np.log(0.95))],
         "H-lowk": [(0.3, np.log(0.95)), (0.6, np.log(0.98)), (0.15, np.log(0.92))],
         "H-floor": [(1.0, np.log(1.01)), (5.0, np.log(1.25)), (10.0, np.log(2.0))]}


@pytest.mark.parametrize("name", HK.NAMES)
def test_kspace_spot_values_by_hand(name):
    f = HK.profile(T_K, name, 1.0)
    for k, want in SPOTS[name]:
        assert f(np.array([k]))[0] == pytest.approx(want, rel=1e-12, abs=1e-15), (name, k)
    k, want = SPOTS[name][0]                                                     # the multiplier scales the base amplitude
    a2 = HK.profile(T_K, name, 2.0)(np.array([k]))[0]
    assert a2 == pytest.approx({"H-osc": np.log(1.10), "H-lowk": np.log(0.90), "H-floor": np.log(1.02)}[name], rel=1e-12)


@pytest.mark.parametrize("N", [64, 128, 256, 512])
@pytest.mark.parametrize("name", HK.NAMES)
def test_kspace_spectrum_positive_and_finite_on_the_analysis_range(name, N):
    L = N * 0.4
    k = np.geomspace(2 * 2 * np.pi / L, 5.0, 4001)
    for m in T_K["amplitude_multipliers"]:
        P = np.exp(0.0 - 2.0 * np.log(k) + HK.profile(T_K, name, m)(k))
        assert np.isfinite(P).all() and (P > 0).all(), (name, N, m)
    assert np.isfinite(HK.profile(T_K, name, 2.0)(np.array([1e-3, 2 * np.pi / 204.8, 7.85]))).all()   # also outside the range: k_f(512) .. Nyquist


@pytest.mark.parametrize("name", HK.NAMES)
def test_kspace_multiplier_zero_leaves_the_base_spectrum_unchanged(name, tmp_path, hooked):
    k = np.geomspace(0.05, 8, 200)
    assert np.array_equal(HK.profile(T_K, name, 0.0)(k), np.zeros_like(k))
    cfg = yaml.safe_load((ROOT / "configs" / "m7_dev.yaml").read_text())
    th = np.array([[0.1, 2.0], [-0.2, 1.8]])
    base = {f: m7.summaries_at(f, 64, cfg, th, 11, "ps") for f in ("gaussian", "lognormal")}
    pix, ks, _ = P.load_family(_standin_root(tmp_path), "all")
    P.install(pix, {**ks, "profiles": T_K["profiles"]})                          # the transcribed forms
    for f in base:
        assert np.array_equal(m7.summaries_at(f, 64, cfg, th, 11, "ps", name, 0.0), base[f]), (name, f)


def test_pixel_window_is_the_quoted_fourier_multiplication():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2, 16, 16))
    y = HX.pixel_window(x, 0.75)
    kx = 2 * np.pi * np.fft.fftfreq(16)
    w = np.exp(-0.75 ** 2 * (kx[:, None] ** 2 + kx[None, :] ** 2) / 2)
    assert np.allclose(np.fft.fft2(y), np.fft.fft2(x) * w, atol=1e-12)           # exp(-sigma^2 |k_pix|^2 / 2), k_pix in rad/pixel
    assert np.allclose(y.mean((1, 2)), x.mean((1, 2)), atol=1e-14)               # periodic, k = 0 untouched
    assert np.allclose(HX.pixel_window(x, 0.0), x, atol=1e-14)
    one = np.zeros((1, 16, 16)); one[0, 0, 0] = 1.0                              # periodic boundary: the kernel wraps around
    k = HX.pixel_window(one, 0.75)[0]
    assert k[0, 1] == pytest.approx(k[0, -1], rel=1e-12) and k[1, 0] == pytest.approx(k[-1, 0], rel=1e-12)


def test_sparse_artifacts_as_quoted():
    f = T_P["families"]["sparse_artifacts"]
    assert HX.n_pixels(64, f["fraction_of_pixels"]) == 20 and HX.n_pixels(128, 0.005) == 82 and HX.n_pixels(512, 0.005) == 1311
    rng = np.random.default_rng(1)
    x = 1.0 + 0.3 * rng.normal(size=(3, 64, 64))
    idx = [HX.map_index(7, r) for r in range(3)]
    y = HX.sparse_artifacts(x, idx, f["fraction_of_pixels"], f["value_field_std"], f["seed"])
    for i in range(3):
        pos = np.random.default_rng([20261223, 64, idx[i]]).choice(64 * 64, size=20, replace=False)
        assert len(set(pos)) == 20
        want = x[i].mean() + 5.0 * x[i].std(ddof=0)                              # replaced, with mean and std before insertion
        assert np.array_equal(np.flatnonzero(y[i] != x[i]), np.sort(pos))
        assert np.all(y[i].reshape(-1)[pos] == want)
    assert np.array_equal(x, 1.0 + 0.3 * np.random.default_rng(1).normal(size=(3, 64, 64)))   # input untouched
    p0 = set(HX.artifact_positions(64, idx[0], 0.005, 20261223))                  # independent across maps and seed sets
    assert p0 != set(HX.artifact_positions(64, idx[1], 0.005, 20261223)) and p0 != set(HX.artifact_positions(64, HX.map_index(8, 0), 0.005, 20261223))
    with pytest.raises(ValueError):
        HX.map_index(-1, 0)
    with pytest.raises(ValueError):
        HX.map_index(0, 2 ** 32)


def test_artifact_positions_follow_the_map_row_and_tag_through_the_hook(tmp_path, hooked):
    """The hook gives map row r of seed set `tag` the index map_index(tag, r) for both simulation paths, so batching does not matter."""
    cfg = yaml.safe_load((ROOT / "configs" / "m7_dev.yaml").read_text())
    pix, ks, _ = P.load_family(_standin_root(tmp_path), "pixel")
    P.install(pix, ks)
    th = np.tile([[0.0, 2.0]], (6, 1))
    a = m7.summaries_at("gaussian", 64, dict(cfg, batch=6), th, 21, "ps", "sparse_artifacts")
    b = m7.summaries_at("gaussian", 64, dict(cfg, batch=6), th, 22, "ps", "sparse_artifacts")
    assert not np.array_equal(a, b)
    wcfg = yaml.safe_load((ROOT / "configs" / "wp1_lognormal.yaml").read_text()) | {"n_sims": 6, "batch": 3, "calib_maps": 8}
    seen = []
    orig = HX.sparse_artifacts
    try:
        HX.sparse_artifacts = lambda maps, idx, *r: (seen.append(list(idx)), orig(maps, idx, *r))[1]
        simulate.run_cell("gaussian", 64, wcfg, 1, [("a", (0.0, 2.0), "sparse_artifacts")], seed_tag=5)
    finally:
        HX.sparse_artifacts = orig
    assert sorted(i for s_ in seen for i in s_) == [HX.map_index(5, r) for r in range(6)]


# ---------------------------------------------------------------------------------------------------------------------------------
# sampling failures (user decision 29 Dec: isolate, count, secondary table)
# ---------------------------------------------------------------------------------------------------------------------------------
NPE_DIR = ROOT / "results" / "wp2npe2"


def _wp2_ens():
    from msbi import io, npe
    cfg = yaml.safe_load((ROOT / "configs" / "wp2_influence.yaml").read_text())
    prior = npe.box_prior(cfg["prior"]["lo"], cfg["prior"]["hi"])
    mem = sorted((io.load_run(d).config["seed"], d) for d in io.list_runs(ROOT / "results", "wp2npe2")
                 if (lambda c: (c["field"], c["N"], c["summary"]) == ("gaussian", 64, "ps"))(io.load_run(d).config))
    return cfg, npe.EnsemblePosterior([npe.load_posterior(d, prior) for _, d in mem])


class _FailOn:
    """Ensemble whose rejection sampling raises sbi's LowAcceptanceError while wp2.run_cell_m4 is in the case of profile `prof`."""

    def __init__(self, ens, prof):
        self.ens, self.prof, self.raised = ens, prof, 0

    def sample_batched(self, shape, x, **kw):
        if kw.get("reject_outside_prior", True):
            f = sys._getframe(1)
            while f is not None and f.f_code.co_name != "run_cell_m4":
                f = f.f_back
            if f is not None and f.f_locals.get("p") == self.prof and "xa" in f.f_locals:
                from sbi.samplers.rejection.rejection import LowAcceptanceError
                self.raised += 1
                raise LowAcceptanceError("injected: no sample accepted")
        return self.ens.sample_batched(shape, x=x, **kw)

    def log_prob_batched(self, *a, **k):
        return self.ens.log_prob_batched(*a, **k)


@pytest.mark.skipif(not NPE_DIR.exists(), reason="frozen NPEs not present")
def test_an_injected_sampling_failure_in_one_profile_leaves_O1_and_the_other_profiles_bitwise_unchanged(tmp_path, hooked):
    from msbi import wp2
    cfg, ens = _wp2_ens()
    th0 = np.array([[0.1, 2.05]])
    kw = dict(ks=(1, 5, 25), S_truth=50, S_direct=50, n_fwd=32, n_fid=75, n_alt=50, n_sets=2, set_size=25, n_truth=25, n_a1=25, log=lambda *_: None)
    prof = ["S1", "S2", "O1"]

    def run(e):
        return wp2.run_cell_m4("gaussian", 64, "ps", th0, e, cfg, prof, [1.0], **kw)[0]
    a = run(ens)                                                                   # frozen code, no hook
    pix, ks, _ = P.load_family(_standin_root(tmp_path), "pixel")
    P.install(pix, ks)
    P._STATE["failures"] = []
    c = run(ens)                                                                   # hook, no failure: identical
    assert c.equals(a) and P._STATE["failures"] == []
    fe = _FailOn(ens, "S1")
    b = run(fe)                                                                    # hook, injected failure in S1
    assert fe.raised == 3
    rec = P._STATE["failures"]
    assert sorted(r["call"] for r in rec) == ["direct_paired", "direct_unpaired", "truth"]
    assert {(r["profile"], r["amp"], r["theta0_idx"], r["reason"]) for r in rec} == {("S1", 1.0, 0, "posterior outside prior box")}
    for p_ in ("S2", "O1"):
        assert b[b.profile == p_].reset_index(drop=True).equals(a[a.profile == p_].reset_index(drop=True)), p_
    assert len(b[b.profile == "S1"]) == len(a[a.profile == "S1"]) and np.isfinite(b[b.profile == "S1"][V.RAW_M4_COLS].to_numpy(float)).all()
    prim, fail = V.split_failed(b, V.failed_case_set(rec))
    assert set(prim.profile) == {"S2", "O1"} and set(fail.profile) == {"S1"}
    sec = V.secondary_failed_table(fail.assign(btrue_norm=np.linalg.norm(fail[["btrue_lnA", "btrue_n"]].to_numpy(), axis=1),
                                                                                        rel_err=0.0))
    assert len(sec) == 1 and sec.label.iloc[0].startswith("EXPLORATORY") and sec.failed_cases.iloc[0] == 1


def test_a_base_input_failure_is_not_isolated(hooked):
    """A failure outside a profile case (e.g. the base simulator's runs) is raised as before."""
    from sbi.samplers.rejection.rejection import LowAcceptanceError

    def boom(ens, S, seed, batch=1000):
        def f(x):
            raise LowAcceptanceError("injected")
        return f
    g = P.isolate_sampling_failures(boom, None, 10, 0)
    with pytest.raises(LowAcceptanceError):
        g(np.zeros((3, 4)))


@pytest.mark.skipif(not (ROOT / "results" / "wp2inf").exists(), reason="dev runs not present")
@pytest.mark.filterwarnings("ignore:All-NaN slice encountered:RuntimeWarning")    # the same l1 flag rows as the dev reproduction test
def test_failed_cases_leave_the_primary_tables_and_are_counted_beside_the_h2_rows():
    from msbi import wp2
    tp, _ = wp2.load_m4(ROOT / "results", experiment="wp2inf", design="paired")
    cases = tp[(tp.field == "gaussian") & (tp.N == 64) & (tp.summary == "ps") & (tp.profile == "S1")].drop_duplicates(V.FAIL_KEY)
    rec = [dict(zip(V.FAIL_KEY, r)) for r in cases[V.FAIL_KEY].itertuples(index=False)]
    t = V.h2_tables("wp2inf", failed=V.failed_case_set(rec))
    assert t["h2_fail_n"] == len(cases) == 25 and t["h2_case_n"] == len(tp.drop_duplicates(V.FAIL_KEY))
    assert len(t["h2_failed_secondary"]) == 1 and t["h2_fail_by_profile"].failed_cases.tolist() == [25]
    vt = V.verdict_table({**V.dev_tables(), **{k: v for k, v in t.items()}}).set_index("check")
    for c in V.H2_NPE_ROWS:
        assert vt.sampling_failures[c] == f"25 of {t['h2_case_n']} cases" and not vt.verdict[c].startswith("UNDEFINED (all")
    assert vt.sampling_failures.isna()["v_h2_acc_cnn"] and vt.sampling_failures.isna()["v_resid"]


def test_a_row_is_undefined_only_if_all_its_cases_fail():
    t = V.dev_tables()
    vt = V.verdict_table({**t, "h2_case_n": 40, "h2_fail_n": 39}).set_index("check")
    assert list(vt.verdict) == DEV_VERDICTS
    vt = V.verdict_table({**t, "h2_case_n": 40, "h2_fail_n": 40}).set_index("check")
    for c in V.H2_NPE_ROWS:
        assert vt.verdict[c] == "UNDEFINED (all 40 cases: posterior outside prior box)"
    assert vt.verdict["v_h2_acc_cnn"] == "map (b) PASS" and vt.verdict["v_resid"] == "PASS"


# ---------------------------------------------------------------------------------------------------------------------------------
# exact cache of failed rejection calls (technical-lead decision 29 Dec, option C)
# ---------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.skipif(not NPE_DIR.exists(), reason="frozen NPEs not present")
def test_a_cached_failure_gives_rows_bitwise_identical_to_a_fresh_one(tmp_path, monkeypatch, hooked):
    from msbi import wp2
    cfg, ens = _wp2_ens()
    th0 = np.array([[0.1, 2.05]])
    kw = dict(ks=(1, 5, 25), S_truth=50, S_direct=50, n_fwd=32, n_fid=75, n_alt=50, n_sets=2, set_size=25, n_truth=25, n_a1=25, log=lambda *_: None)
    pix, ks, _ = P.load_family(_standin_root(tmp_path), "pixel")
    P.install(pix, ks)
    monkeypatch.setenv(P.ENV_CACHE, str(tmp_path / "cache"))
    monkeypatch.setenv(P.ENV_HITS, str(tmp_path / "hits.jsonl"))
    P._STATE["failures"] = []
    fe = _FailOn(ens, "S1")
    fresh = wp2.run_cell_m4("gaussian", 64, "ps", th0, fe, cfg, ["S1", "O1"], [1.0], **kw)[0]
    assert fe.raised == 3 and len(list((tmp_path / "cache").glob("*.npz"))) == 3 and not (tmp_path / "hits.jsonl").exists()
    fe2 = _FailOn(ens, "S1")
    cached = wp2.run_cell_m4("gaussian", 64, "ps", th0, fe2, cfg, ["S1", "O1"], [1.0], **kw)[0]
    assert fe2.raised == 0                                                         # no rejection attempted: all three calls hit
    assert cached.equals(fresh)
    hits = P.aggregate_hits(tmp_path / "hits.jsonl")
    assert hits["n"] == 3 and sorted(h["call"] for h in hits["hits"]) == ["direct_paired", "direct_unpaired", "truth"]
    rec = P._STATE["failures"]
    assert len(rec) == 6 and sum("cache_hit" in r for r in rec) == 3


def _fake_case_call(g, x, xa=None):
    """Call g as wp2.run_cell_m4 does, with the frame locals _wp2_case reads."""
    def run_cell_m4():
        field, N, summary, t, p, m = "gaussian", 64, "ps", 0, "S1", 1.0
        lo, hi = np.array([-1.0, 1.0]), np.array([1.0, 3.0])
        xa, xu = xa_, None
        return g(xa[:3]), (field, N, summary, t, p, m, lo, hi, xa, xu)
    xa_ = x if xa is None else xa
    return run_cell_m4()[0]


def test_cache_misses_on_other_bytes_or_seed_and_never_stores_a_success(tmp_path, monkeypatch, hooked):
    from sbi.samplers.rejection.rejection import LowAcceptanceError
    import torch
    calls = []

    class Net(torch.nn.Module):
        def __init__(self, w):
            super().__init__()
            self.w = torch.nn.Parameter(torch.tensor([w]))

    class Ens:
        def __init__(self, w, fail):
            self.members, self.fail = [Net(w)], fail

    def pmf(ens, S, seed, batch=1000):
        def f(x):
            calls.append((type(ens).__name__, seed))
            if isinstance(ens, Ens) and ens.fail:
                raise LowAcceptanceError("injected")
            return np.asarray(x, dtype=float)[:, :2] * 0 + seed
        return f
    monkeypatch.setenv(P.ENV_CACHE, str(tmp_path / "cache"))
    monkeypatch.setenv(P.ENV_HITS, str(tmp_path / "hits.jsonl"))
    P._STATE["failures"] = []
    x = np.arange(12, dtype=float).reshape(4, 3)
    ens = Ens(0.5, True)
    a = _fake_case_call(P.isolate_sampling_failures(pmf, ens, 10, 7), x)          # fresh failure: rejection, then box projection
    assert calls == [("Ens", 7), ("BoxEnsemble", 7)]
    b = _fake_case_call(P.isolate_sampling_failures(pmf, ens, 10, 7), x)          # same bytes, posterior, seed, S: a hit
    assert np.array_equal(a, b) and len(calls) == 2
    _fake_case_call(P.isolate_sampling_failures(pmf, ens, 10, 7), x + 1e-3)       # other bytes: a miss
    assert len(calls) == 4
    _fake_case_call(P.isolate_sampling_failures(pmf, ens, 10, 8), x)              # other seed: a miss
    assert len(calls) == 6
    _fake_case_call(P.isolate_sampling_failures(pmf, ens, 11, 7), x)              # other sample count: a miss
    assert len(calls) == 8
    _fake_case_call(P.isolate_sampling_failures(pmf, Ens(0.6, True), 10, 7), x)   # other member parameters: a miss
    assert len(calls) == 10
    n_cached = len(list((tmp_path / "cache").glob("*.npz")))
    assert n_cached == 5 and P.aggregate_hits(tmp_path / "hits.jsonl")["n"] == 1
    ok = Ens(0.5, False)
    for _ in range(2):                                                            # successes are never cached: each call samples
        _fake_case_call(P.isolate_sampling_failures(pmf, ok, 10, 9), x)
    assert len(calls) == 12 and len(list((tmp_path / "cache").glob("*.npz"))) == n_cached


# ---------------------------------------------------------------------------------------------------------------------------------
# acceptance rule (user decision 29 Dec): < 1e-4 accepted in the first 10^6 proposals of a rejection call = posterior outside the box
# ---------------------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def rule():
    """sbi's accept_reject_sample with and without the Part B rule (restored afterwards)."""
    from sbi.samplers.rejection import rejection
    saved = rejection.accept_reject_sample
    orig = getattr(saved, "_orig", saved)
    rejection.accept_reject_sample = orig
    P.install_acceptance_rule()
    yield rejection, orig, rejection.accept_reject_sample
    rejection.accept_reject_sample = saved


def _synthetic(p_accept, n_obs=1):
    """A synthetic posterior: proposal U(0, 1) per observation, accepted where theta < p (acceptance p exactly in expectation);
    counts every proposal drawn."""
    import torch
    drawn = [0]

    def proposal(sample_shape, condition):
        drawn[0] += int(sample_shape[0])
        return torch.rand(int(sample_shape[0]), condition.shape[0], 1)

    def accept(theta):
        return theta[..., 0] < p_accept
    return proposal, accept, dict(condition=torch.zeros(n_obs, 1)), drawn


def _sample(fn, p_accept, num_samples, seed=3):
    import torch
    proposal, accept, kw, drawn = _synthetic(p_accept)
    torch.manual_seed(seed)
    out = fn(proposal=proposal, accept_reject_fn=accept, num_samples=num_samples, max_sampling_batch_size=10_000, proposal_sampling_kwargs=kw)
    return out, drawn[0]


def test_rule_acceptance_1e5_fails_at_1e6_draws(rule, tmp_path, monkeypatch):
    rejection, orig, patched = rule
    with pytest.raises(rejection.LowAcceptanceError) as e:
        _sample(patched, 1e-5, 1000)
    err = e.value
    assert err.num_drawn == P.ACCEPT_DRAWS and err.num_accepted[0] < 100 and err.acceptance_rate[0] < P.ACCEPT_MIN
    assert err.acceptance_rate[0] == err.num_accepted[0] / P.ACCEPT_DRAWS and "first 1000000 proposals" in str(err)
    proposal, accept, kw, drawn = _synthetic(1e-5)                     # stopped in the batch that reaches 10^6 (batch 10,000)
    with pytest.raises(rejection.LowAcceptanceError):
        patched(proposal=proposal, accept_reject_fn=accept, num_samples=1000, max_sampling_batch_size=10_000, proposal_sampling_kwargs=kw)
    assert P.ACCEPT_DRAWS <= drawn[0] < P.ACCEPT_DRAWS + 10_000
    # through the driver: the failure record carries the measured acceptance, and the posterior call is in the acceptance log
    monkeypatch.setenv(P.ENV_ACC, str(tmp_path / "acc.jsonl"))
    P._STATE["failures"] = []

    def pmf(ens, S, seed, batch=1000):
        def f(x):
            if type(ens).__name__ == "BoxEnsemble":
                return np.zeros((len(x), 2))
            _sample(rejection.accept_reject_sample, 1e-5, 1000)
        return f
    _fake_case_call(P.isolate_sampling_failures(pmf, object(), 10, 7), np.zeros((4, 3)))
    (rec,) = P._STATE["failures"]
    assert rec["rule"] == "below_1e-4_in_first_1e6" and rec["acceptance_min"] < P.ACCEPT_MIN and rec["proposals"] >= P.ACCEPT_DRAWS
    acc = P.aggregate_acceptance(tmp_path / "acc.jsonl")
    assert acc["n_calls"] == 1 and acc["calls"][0][-1] == "below_1e-4_in_first_1e6" and acc["calls"][0][6] == "truth"
    assert P.aggregate_failures(tmp_path / "none.jsonl")["records"] == []


def test_rule_acceptance_1e3_succeeds_bitwise_identical_to_before(rule, tmp_path, monkeypatch):
    import torch
    rejection, orig, patched = rule
    monkeypatch.setenv(P.ENV_ACC, str(tmp_path / "acc.jsonl"))
    (s0, a0), d0 = _sample(orig, 1e-3, 1500)                         # needs ~1.5e6 draws: the rule is checked at 10^6 and passes
    (s1, a1), d1 = _sample(patched, 1e-3, 1500)
    assert d0 == d1 > P.ACCEPT_DRAWS
    assert torch.equal(s0, s1) and torch.equal(a0, a1) and s1.dtype == s0.dtype
    r = json.loads((tmp_path / "acc.jsonl").read_text().splitlines()[-1])
    assert r["outcome"] == "ok" and r["call"] is None and r["acc_min"] > P.ACCEPT_MIN            # logged with its acceptance at 10^6


def test_rule_zero_acceptance_is_unchanged(rule):
    rejection, orig, patched = rule
    errs = []
    for fn in (orig, patched):
        with pytest.raises(rejection.LowAcceptanceError) as e:
            _sample(fn, 0.0, 1000)
        errs.append(e.value)
    a, b = errs
    assert type(a) is type(b) and str(a) == str(b) and "accepted no sample" in str(b)
    assert (a.num_drawn, a.num_accepted, a.acceptance_rate, a.timed_out) == (b.num_drawn, b.num_accepted, b.acceptance_rate, b.timed_out)
