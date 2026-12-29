"""M7 Part B driver and verdict script, tested on a SYNTHETIC STAND-IN held-out family only (tests/fixtures/*_standin.yaml copied into a
temporary root with its own seal list). No test here opens, parses or hashes configs/heldout.yaml or configs/heldout_pixel.yaml."""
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
from msbi import heldout, m7, simulate, summaries  # noqa: E402


def _standin_root(tmp_path, corrupt=None):
    r = tmp_path / "standin"
    (r / "configs").mkdir(parents=True)
    shutil.copy(FIX / "heldout_kspace_standin.yaml", r / P.KS_REL)
    shutil.copy(FIX / "heldout_pixel_standin.yaml", r / P.PIX_REL)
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
    saved = (simulate._profile, summaries.summarize, simulate.CnnSpec.fn, dict(P._STATE))
    yield
    simulate._profile, summaries.summarize, simulate.CnnSpec.fn = saved[:3]
    P._STATE.clear()
    P._STATE.update(saved[3])


@pytest.mark.parametrize("which", [P.KS_REL, P.PIX_REL])
def test_wrong_hash_aborts_before_any_parse(tmp_path, monkeypatch, which):
    root = _standin_root(tmp_path, corrupt=which)
    monkeypatch.setattr(heldout.yaml, "safe_load", lambda *a, **k: pytest.fail("a sealed file was parsed before the seal check"))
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


def test_kspace_family_is_parsed_after_the_seal_check_and_raises_when_used(tmp_path, hooked):
    root = _standin_root(tmp_path)
    pix, ks, seal = P.load_family(root, "all")
    assert ks == ["KS1"] and [o["type"] for o in pix["operators"]] == ["gaussian_window", "artifacts"] and set(seal) == {P.KS_REL, P.PIX_REL}
    P.install(pix, ks)
    with pytest.raises(NotImplementedError):
        simulate._profile("KS1", 64, 0.4, 5.0, 1.0)


def test_hook_leaves_base_and_dev_profiles_bitwise_unchanged_and_alters_only_the_heldout_profile(tmp_path, hooked):
    cfg = yaml.safe_load((ROOT / "configs" / "m7_dev.yaml").read_text())
    th = np.array([[0.1, 2.0], [-0.2, 1.8], [0.0, 2.2]])
    calls = [(f, p) for f in ("gaussian", "lognormal") for p in (None, "S1", "O1")]
    before = {c: m7.summaries_at(c[0], 64, cfg, th, 7, "ps", c[1], 1.0) for c in calls}
    wcfg = yaml.safe_load((ROOT / "configs" / "wp1_lognormal.yaml").read_text()) | {"n_sims": 16, "batch": 8, "calib_maps": 8}
    sett = [("fid", (0.0, 2.0), None), ("s1", (0.0, 2.0), "S1"), ("hp", (0.0, 2.0), P.PIXEL_PROFILE)]
    run_before = simulate.run_cell("lognormal", 64, wcfg, 1, sett[:2], seed_tag=3)["arrays"]
    pix, ks, _ = P.load_family(_standin_root(tmp_path), "pixel")
    P.install(pix, ks)
    for c in calls:
        assert np.array_equal(m7.summaries_at(c[0], 64, cfg, th, 7, "ps", c[1], 1.0), before[c]), c
    hp = m7.summaries_at("gaussian", 64, cfg, th, 7, "ps", P.PIXEL_PROFILE, 1.0)
    assert np.array_equal(hp, m7.summaries_at("gaussian", 64, cfg, th, 7, "ps", P.PIXEL_PROFILE, 2.0))    # deterministic; no amplitude
    ratio = (hp - before[("gaussian", None)]).mean(0)                                                      # log PS: the window suppresses high k
    assert ratio[-1] < ratio[0] - 0.5 and abs(ratio[0]) < 0.2
    run_after = simulate.run_cell("lognormal", 64, wcfg, 1, sett, seed_tag=3)["arrays"]
    for k in run_before:
        assert np.array_equal(run_after[k][:2], run_before[k]), k                                         # fid and S1 unchanged
        assert not np.allclose(run_after[k][2], run_after[k][0]), k                                       # HPIX altered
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
def test_the_heldout_computation_reproduces_the_dev_csvs_from_the_raw_dev_runs():
    raw = {**V.h1_tables("wp1", "wp1c", V.DEV_PROFILES_H1), **V.h2_tables("wp2inf"), **V.cnn_tables("m5fix_cnninf"), **V.remedy_tables("m7dev")}
    a, b = V.verdict_table(V.dev_tables()), V.verdict_table(raw)
    assert list(a.verdict) == list(b.verdict) == DEV_VERDICTS
    same = (a.statistic == b.statistic).to_numpy()
    assert same.sum() >= len(a) - 1, list(a.statistic[~same])                 # one statistic differs by the CSV's 4-decimal rounding (-0.9015)


NEED = [ROOT / "results" / d for d in ("wp2npe2", "m7npe3x", "wp2cnn_norm", "m7dev")]


@pytest.mark.skipif(not all(p.exists() for p in NEED), reason="frozen NPEs / CNNs not present")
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
        assert meta["profiles"] == [P.PIXEL_PROFILE] and meta["commit"] and "m7_dev_commit" in meta and set(meta["steps"]) == {"h1", "h2", "cnn", "m7", "mix"}
        assert meta["seal"][P.PIX_REL] == hashlib.sha256((root / P.PIX_REL).read_bytes()).hexdigest()
        for e in exps[:-1]:
            assert list((ROOT / "results" / e).glob("*/meta.json")), e
        held, missing = V.heldout_tables(suffix)
        assert not missing, missing
        ho = V.verdict_table(held)
        assert len(ho) == len(V.ROWS) and not ho.verdict.str.startswith("ERROR").any(), ho[ho.verdict.str.startswith("ERROR")].statistic.tolist()
        # the held-out profile was really simulated: D1 under HPIX differs from matched A1 (the stand-in window is strong)
        assert held["residual"].n_groups.iloc[0] > 0
    finally:
        for e in exps:
            shutil.rmtree(ROOT / "results" / e, ignore_errors=True)
        for d in (ROOT / "results" / "m7mix").glob("*"):
            c = d / "config.yaml"
            if c.exists() and yaml.safe_load(c.read_text()).get("experiment") == "m7dev_ho" + suffix:
                shutil.rmtree(d)
