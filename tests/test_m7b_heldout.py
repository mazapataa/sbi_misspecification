"""M7b held-out driver (scripts/run_m7b_heldout.py; CLAUDE.md sec. 3m): seal and commit gates, and the dev dry run against stage 2.
The sealed file configs/m7b_heldout.yaml is hashed and copied as bytes here, never parsed."""
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_m7b_heldout as H  # noqa: E402


def _root(tmp_path, opening, tamper=False):
    (tmp_path / "configs").mkdir()
    b = (ROOT / H.HO_REL).read_bytes()
    (tmp_path / H.HO_REL).write_bytes(b + (b"\n# tampered\n" if tamper else b""))
    shutil.copy(ROOT / H.SEAL_REL, tmp_path / H.SEAL_REL)
    line = f"{H.OPENING_PREFIX} 2027-01-01T00:00:00Z, HEAD abc.**\n" if opening else ""
    (tmp_path / "CLAUDE.md").write_text(f"# x\n\n## 3l. other\n{H.OPENING_PREFIX} in the wrong section**\n\n## 3m. M7b registration\ntext\n{line}\n## 4. next\n")
    return tmp_path


def test_real_seal_hash_matches_and_a_copy_without_an_opening_line_stays_closed(tmp_path, monkeypatch):
    """The file was opened on 31 Dec 2026 (opening line in sec. 3m): the real seal check passes on the hash alone (no parse); a copy of the
    root without the opening line must still refuse before any parse."""
    monkeypatch.setattr(H.yaml, "safe_load", lambda *a, **k: pytest.fail("the sealed file was parsed"))
    assert H.opening_line(ROOT) is not None
    assert H.check_seal(ROOT) == "582ef0280fef165e762a2a130e3a58cc9b39d2bc3d3b1ff60021187247b2d17c"
    r = _root(tmp_path, opening=False)
    with pytest.raises(H.SealError, match="opening line"):
        H.load_heldout(r)


def test_seal_refuses_a_tampered_file_even_with_an_opening_line(tmp_path, monkeypatch):
    monkeypatch.setattr(H.yaml, "safe_load", lambda *a, **k: pytest.fail("the sealed file was parsed"))
    r = _root(tmp_path, opening=True, tamper=True)
    with pytest.raises(H.SealError, match="sha256"):
        H.load_heldout(r)


def test_opening_line_must_be_in_section_3m(tmp_path):
    r = _root(tmp_path, opening=False)
    assert H.opening_line(r) is None                                   # the line in sec. 3l does not count
    with pytest.raises(H.SealError, match="opening line"):
        H.check_seal(r)
    (tmp_path / "b").mkdir()
    r2 = _root(tmp_path / "b", opening=True)
    assert H.check_seal(r2) == H.hashlib.sha256((ROOT / H.HO_REL).read_bytes()).hexdigest()   # hash only; no parse


def test_phase_two_refuses_without_a_committed_phase_one_file(tmp_path):
    git = lambda *a: subprocess.run(["git", "-C", str(tmp_path), *a], check=True, capture_output=True)
    git("init", "-q")
    git("config", "user.email", "t@example.invalid")
    git("config", "user.name", "t")
    f = tmp_path / "phase1.csv"
    f.write_text("a,b\n1,2\n")
    with pytest.raises(H.CommitError, match="not committed"):
        H.require_committed(f, tmp_path)
    git("add", "phase1.csv")
    with pytest.raises(H.CommitError, match="differs"):                           # staged but not committed
        H.require_committed(f, tmp_path)
    git("commit", "-q", "-m", "p1")
    assert H.require_committed(f, tmp_path)
    f.write_text("a,b\n1,3\n")
    with pytest.raises(H.CommitError, match="differs"):
        H.require_committed(f, tmp_path)


S2 = ROOT / "results" / "m7b" / "s2c" / "gaussian_64_ps.parquet"


@pytest.mark.skipif(not S2.exists(), reason="stage-2 outputs (results/m7b/s2c) not present")
def test_dev_dry_run_reproduces_the_stage_two_residuals_for_one_unit():
    """Kb a = 0.2, Gaussian N = 64 PS. The driver's array layout and template tags differ from stage 2's, so posterior and template draws
    differ: tolerance = posterior Monte Carlo of a 40-realization group mean (per-observation s.e. ~ 0.03 sigma; stage 1 measured 0.030
    median per observation), 0.03 sigma per group norm and 0.02 for the unit medians."""
    df, _ = H.job(("dev", 2, "gaussian", 64, "ps", {("Kb", 0.2)}))
    s2 = pd.read_parquet(S2)
    s2 = s2[(s2.cls == "D1") & (s2.profile == "Kb") & (s2.strength == 0.2)]
    d1 = df[df.cls == "D1"]
    for n in ("none", "onestep", "iter", "oracle"):
        a = np.linalg.norm(d1.groupby("theta0_idx")[[f"e_{n}_lnA", f"e_{n}_n"]].mean().to_numpy(), axis=1)
        b = np.linalg.norm(s2.groupby("theta0_idx")[[f"e_{n}_lnA", f"e_{n}_n"]].mean().to_numpy(), axis=1)
        assert np.max(np.abs(a - b)) < 0.03, (n, a, b)
        assert abs(np.median(a) - np.median(b)) < 0.02, n
    assert np.isfinite(df.filter(like="e_").to_numpy()).all()
