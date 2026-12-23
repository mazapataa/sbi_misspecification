"""M0 checks: fixed thresholds, sealed held-out files (hash only, never parsed) and package import."""
import hashlib
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"


def test_msbi_imports():
    import msbi  # noqa: F401


def test_thresholds_values():
    t = yaml.safe_load((CONFIGS / "thresholds.yaml").read_text())
    assert t["b_tol"] == 0.3
    assert t["gamma2_req"] == {"beta_0.5": 130, "beta_0.9": 280}
    assert t["h2_relative_error"] == {"pass_max": 0.25, "fail_min": 0.5}
    assert t["h3_balanced_accuracy_min"] == 0.8
    assert t["class_recall_chance"] == 0.25
    assert t["coverage_tolerance"] == 0.03


def _recorded_hashes():
    # Read the hash list only; the sealed files themselves are never parsed here (CLAUDE.md rule 6).
    out = {}
    for line in (CONFIGS / "heldout.sha256").read_text().splitlines():
        digest, name = line.split(None, 1)
        out[name.strip()] = digest
    return out


def _check(name):
    recorded = _recorded_hashes()[name]
    actual = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
    assert actual == recorded, f"{name} no longer matches its sealed SHA-256"


def test_heldout_yaml_sealed():
    _check("configs/heldout.yaml")


def test_heldout_pixel_yaml_sealed():
    _check("configs/heldout_pixel.yaml")
