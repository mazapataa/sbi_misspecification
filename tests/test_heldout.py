"""Held-out loader and pixel operators, tested on a synthetic stand-in only. Nothing here opens configs/heldout*.yaml."""
import hashlib
from pathlib import Path

import numpy as np
import pytest
import yaml

from msbi import heldout

STANDIN = Path(__file__).parent / "fixtures" / "heldout_pixel_standin.yaml"


def test_sha256_and_seal_verification(tmp_path):
    h = hashlib.sha256(STANDIN.read_bytes()).hexdigest()
    assert heldout.sha256_file(STANDIN) == h and heldout.verify_seal(STANDIN, h) == h
    with pytest.raises(heldout.SealError):
        heldout.verify_seal(STANDIN, "0" * 64)
    f = tmp_path / "x.sha256"
    f.write_text(f"{h}  configs/a.yaml\n{'1' * 64}  configs/b.yaml\n")
    assert heldout.read_seal(f) == {"configs/a.yaml": h, "configs/b.yaml": "1" * 64}


def test_seal_file_lists_both_sealed_files_without_opening_them():
    assert set(heldout.read_seal()) == {"configs/heldout.yaml", "configs/heldout_pixel.yaml"}


def test_load_pixel_spec_validates_schema_and_operators(tmp_path):
    spec = heldout.load_pixel_spec(STANDIN, heldout.sha256_file(STANDIN))
    assert [o["type"] for o in spec["operators"]] == ["gaussian_window", "artifacts"]
    for bad in ({"schema": "other/1", "operators": []}, {"schema": heldout.PIXEL_SCHEMA, "operators": [{"type": "blur"}]},
                {"schema": heldout.PIXEL_SCHEMA, "operators": [{"type": "artifacts", "fraction": 0.1}]}):
        p = tmp_path / "bad.yaml"
        p.write_text(yaml.safe_dump(bad))
        with pytest.raises(ValueError):
            heldout.load_pixel_spec(p)
    with pytest.raises(heldout.SealError):
        heldout.load_pixel_spec(STANDIN, "0" * 64)


def test_kspace_loader_requires_schema_and_families(tmp_path):
    p = tmp_path / "k.yaml"
    p.write_text(yaml.safe_dump({"schema": heldout.KSPACE_SCHEMA, "families": [{"name": "F"}]}))
    assert heldout.load_kspace_spec(p)["families"][0]["name"] == "F"
    p.write_text(yaml.safe_dump({"schema": heldout.KSPACE_SCHEMA, "families": []}))
    with pytest.raises(ValueError):
        heldout.load_kspace_spec(p)


def test_gaussian_window_preserves_mean_and_has_the_analytic_variance_factor():
    rng = np.random.default_rng(0)
    N, s = 128, 0.75
    x = rng.standard_normal((200, N, N)) + 3.0
    y = heldout.gaussian_window(x, s)
    assert np.allclose(y.mean((1, 2)), x.mean((1, 2)), atol=1e-10)
    k = 2 * np.pi * np.fft.fftfreq(N)
    w2 = np.exp(-s ** 2 * (k[:, None] ** 2 + k[None, :] ** 2)).mean()       # white noise: variance ratio = mean of w^2 over modes
    assert abs(y.var() / x.var() - w2) < 0.02 * w2
    assert np.allclose(heldout.gaussian_window(x, 0.0), x)


def test_artifacts_fraction_and_amplitude():
    rng = np.random.default_rng(1)
    x = np.random.default_rng(2).standard_normal((100, 128, 128))
    y = heldout.artifacts(x, 0.005, 5.0, rng)
    hit = (y != x)
    assert abs(hit.mean() - 0.005) < 4 * np.sqrt(0.005 * 0.995 / hit.size)
    sd = x.std(axis=(1, 2), keepdims=True)
    assert np.allclose((y - x)[hit], np.broadcast_to(5.0 * sd, x.shape)[hit])


def test_apply_is_deterministic_given_the_rng():
    spec = heldout.load_pixel_spec(STANDIN)
    x = np.random.default_rng(3).standard_normal((4, 64, 64))
    assert np.array_equal(heldout.apply_pixel_operators(x, spec, np.random.default_rng(5)), heldout.apply_pixel_operators(x, spec, np.random.default_rng(5)))


def test_no_test_calls_the_sealed_entry_point():
    here = Path(__file__).parent
    me = Path(__file__).name
    for f in here.glob("test_*.py"):
        if f.name != me:
            assert "load_sealed_pixel_spec" not in f.read_text(), f.name
