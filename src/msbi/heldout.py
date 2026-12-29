"""Loader and pixel-space operators for the sealed held-out family (M7 Part B). **Written and tested against a synthetic stand-in
only**: no test, script or module here opens `configs/heldout.yaml` or `configs/heldout_pixel.yaml`.

The schema below ("heldout_pixel/1") is the one the stand-in YAML uses. It was written from the description in PLAN.md (M0: a Gaussian
window of sigma = 0.75 px; 0.5% artifacts at +5 s.d.), NOT from the sealed file, which has not been opened. When the sealed file is first
parsed (Part B, after the seal check), its schema may differ: `load_pixel_spec` rejects unknown schemas and unknown operator types
instead of guessing, so a mismatch stops the run and is reported to the user (CLAUDE.md rule 8).

Operators act on maps of shape (..., N, N), in this order, and are deterministic given the rng:
  gaussian_window{sigma_px}: multiply the Fourier transform by exp(-k^2 sigma^2 / 2) (k in rad per pixel): the mean is preserved.
  artifacts{fraction, amplitude_sd}: each pixel independently (Bernoulli, so the count is random) gets + amplitude_sd * s.d. of the
    map entering this operator. (ASSUMPTION: "0.5% artifacts at +5 s.d." read as independent pixels at +5 times the map's own s.d.)
"""
import hashlib
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
SEAL_FILE = ROOT / "configs" / "heldout.sha256"
PIXEL_SCHEMA = "heldout_pixel/1"
KSPACE_SCHEMA = "heldout_kspace/1"
OPERATORS = {"gaussian_window": {"sigma_px"}, "artifacts": {"fraction", "amplitude_sd"}}


class SealError(RuntimeError):
    pass


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_seal(sha_file=SEAL_FILE):
    """{relative path: sha256} from a `sha256sum`-style file (hashes only; safe to read)."""
    out = {}
    for line in Path(sha_file).read_text().splitlines():
        if line.strip():
            h, name = line.split(None, 1)
            out[name.strip()] = h
    return out


def verify_seal(path, expected_sha256):
    """Raise SealError unless the file's SHA-256 equals `expected_sha256`; returns the digest."""
    h = sha256_file(path)
    if h != expected_sha256:
        raise SealError(f"{path}: sha256 {h} != recorded {expected_sha256}")
    return h


def _parse(path, expected_sha256, schema):
    if expected_sha256 is not None:
        verify_seal(path, expected_sha256)
    spec = yaml.safe_load(Path(path).read_text())
    if not isinstance(spec, dict) or spec.get("schema") != schema:
        raise ValueError(f"{path}: expected schema {schema!r}, found {spec.get('schema') if isinstance(spec, dict) else None!r}")
    return spec


def load_pixel_spec(path, expected_sha256=None):
    """Validated pixel-space specification: {'schema', 'operators': [{'type', ...}]}. Pass the recorded hash for any sealed file."""
    spec = _parse(path, expected_sha256, PIXEL_SCHEMA)
    for op in spec.get("operators", []):
        t = op.get("type")
        if t not in OPERATORS:
            raise ValueError(f"unknown pixel operator {t!r} (known: {sorted(OPERATORS)})")
        missing = OPERATORS[t] - set(op)
        if missing:
            raise ValueError(f"operator {t!r} lacks {sorted(missing)}")
    return spec


def load_kspace_spec(path, expected_sha256=None):
    """Validated k-space specification (schema only). The profile functions of the families are NOT implemented here: their forms are in
    the sealed file and are to be implemented exactly as written once it is opened, with tests against a stand-in."""
    spec = _parse(path, expected_sha256, KSPACE_SCHEMA)
    if not spec.get("families"):
        raise ValueError(f"{path}: no families")
    return spec


def load_sealed_pixel_spec(root=ROOT):
    """THE ONLY entry point that opens the sealed pixel file: verifies its hash against configs/heldout.sha256, then parses. Part B only."""
    rel = "configs/heldout_pixel.yaml"
    return load_pixel_spec(root / rel, read_seal(root / "configs" / "heldout.sha256")[rel])


def gaussian_window(maps, sigma_px):
    maps = np.asarray(maps, dtype=float)
    N = maps.shape[-1]
    k = 2 * np.pi * np.fft.fftfreq(N)                       # rad per pixel
    w = np.exp(-0.5 * sigma_px ** 2 * (k[:, None] ** 2 + k[None, :] ** 2))
    return np.fft.ifft2(np.fft.fft2(maps) * w).real


def artifacts(maps, fraction, amplitude_sd, rng):
    maps = np.asarray(maps, dtype=float)
    sd = maps.std(axis=(-2, -1), keepdims=True)
    return maps + amplitude_sd * sd * (rng.random(maps.shape) < fraction)


def apply_pixel_operators(maps, spec, rng):
    x = np.asarray(maps, dtype=float)
    for op in spec["operators"]:
        x = gaussian_window(x, op["sigma_px"]) if op["type"] == "gaussian_window" else artifacts(x, op["fraction"], op["amplitude_sd"], rng)
    return x
