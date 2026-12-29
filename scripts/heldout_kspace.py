"""Held-out k-space discrepancy family (M7 Part B), transcribed verbatim from the sealed configs/heldout.yaml
(SHA-256 658f1e99a8a76e9dbf5598f2732dbd722fb416abd6efee5dcf24b4d37328db1f; opened 2026-12-29T17:08:22Z at HEAD 2200aa6).

src/ stays identical to tag m7-dev, so the forms live here and are wired into the Part B driver's hook (scripts/run_m7_partB.py).
Each function returns delta_lnP(k) = ln(P*(k) / P_theta0(k)); the pipeline applies it as the development profiles are applied,
P(k) = exp(lnP_theta(k) + delta_lnP(k)) (simulate._spectrum, m7.summaries_at). k is in absolute units (k0 = 1), the same at every area.

At run time `load` parses the sealed file (after the driver's seal check) and requires it to equal TRANSCRIPTION exactly, so the
constants cannot drift from the file; the forms take their constants from the parsed data. Tests never parse the sealed file (CLAUDE.md
rule 6): they use TRANSCRIPTION itself, or a stand-in with the same structure and formulas and other numbers.
"""
from pathlib import Path

import numpy as np
import yaml

# The sealed file's data, verbatim (its comments are not data and are quoted next to the functions instead).
TRANSCRIPTION = {
    "amplitude_multipliers": [0.25, 0.5, 1.0, 1.5, 2.0],
    "profiles": {
        "H-osc": {"description": "zero-mean log-periodic wiggle (BAO-like)",
                  "formula": "ln(1 + a * sin(2*pi*ln(k)/P_osc + phi))",
                  "base_amplitude": {"a": 0.05},
                  "constants": {"P_osc": 2.0, "phi": 0.0}},
        "H-lowk": {"description": "large-scale suppression (finite-box-like); opposite end of k from S1-S4",
                   "formula": "ln(1 - a * (1 - S2(k, kb, p)))   with S2(k, kb, p) = x/(1+x), x = (k/kb)^p",
                   "base_amplitude": {"a": 0.10},
                   "constants": {"kb": 0.3, "p": 2}},
        "H-floor": {"description": "additive white-noise floor (misspecified noise level); high-k enhancement",
                    "formula": "ln(1 + c * k^2)   i.e. P* = P_theta0 + c, since P_theta0 = k^-2 at theta0 = (0, 2)",
                    "base_amplitude": {"c": 0.01},
                    "constants": {}},
    },
}
NAMES = tuple(TRANSCRIPTION["profiles"])                     # ("H-osc", "H-lowk", "H-floor")
MULTIPLIERS = tuple(TRANSCRIPTION["amplitude_multipliers"])


# Sealed text:
#   # amplitude_multipliers multiply each profile's base amplitude (same multipliers as development).
#   amplitude_multipliers: [0.25, 0.5, 1.0, 1.5, 2.0]
def amplitude(spec, name, m):
    (key, base), = spec["profiles"][name]["base_amplitude"].items()
    return base * m


# Sealed text:
#   H-osc:
#     description: zero-mean log-periodic wiggle (BAO-like)
#     formula: "ln(1 + a * sin(2*pi*ln(k)/P_osc + phi))"
#     base_amplitude: {a: 0.05}
#     constants: {P_osc: 2.0, phi: 0.0}
#     # P_osc = 2.0 in ln k gives 2.99 periods over 2k_f..5 at L = 1000 (ln(5/(2*2*pi/1000)) = 5.986).
def h_osc(k, a, P_osc, phi):
    return np.log(1 + a * np.sin(2 * np.pi * np.log(k) / P_osc + phi))


# Sealed text:
#   H-lowk:
#     description: large-scale suppression (finite-box-like); opposite end of k from S1-S4
#     formula: "ln(1 - a * (1 - S2(k, kb, p)))   with S2(k, kb, p) = x/(1+x), x = (k/kb)^p"
#     base_amplitude: {a: 0.10}
#     constants: {kb: 0.3, p: 2}
def S2(k, kb, p):
    x = (np.asarray(k, dtype=float) / kb) ** p
    return x / (1 + x)


def h_lowk(k, a, kb, p):
    return np.log(1 - a * (1 - S2(k, kb, p)))


# Sealed text:
#   H-floor:
#     description: additive white-noise floor (misspecified noise level); high-k enhancement
#     formula: "ln(1 + c * k^2)   i.e. P* = P_theta0 + c, since P_theta0 = k^-2 at theta0 = (0, 2)"
#     base_amplitude: {c: 0.01}
#     constants: {}
def h_floor(k, c):
    return np.log(1 + c * np.asarray(k, dtype=float) ** 2)


FORMS = {"H-osc": h_osc, "H-lowk": h_lowk, "H-floor": h_floor}


def profile(spec, name, m=1.0):
    """delta_lnP(k) of profile `name` at multiplier m with the constants of `spec` (the simulate._profile contract: a function of k).
    The base amplitude times m is the form's first constant (a or c); the named constants follow as keyword arguments."""
    pr = spec["profiles"][name]
    amp = amplitude(spec, name, m)
    const = dict(pr["constants"])
    f = FORMS[name]
    return lambda k: f(np.asarray(k, dtype=float), amp, **const)


def _same_shape(a, b, where="spec"):
    """Same nested keys as the transcription, the same formula / description strings, numbers where numbers are."""
    if isinstance(b, dict):
        if not isinstance(a, dict) or set(a) != set(b):
            raise ValueError(f"{where}: keys {sorted(a) if isinstance(a, dict) else type(a).__name__} != {sorted(b)}")
        for k in b:
            _same_shape(a[k], b[k], f"{where}.{k}")
    elif isinstance(b, str):
        if a != b:
            raise ValueError(f"{where}: {a!r} != the transcribed text {b!r}")
    elif isinstance(b, list):
        if not isinstance(a, list):
            raise ValueError(f"{where}: not a list")
        if all(isinstance(x, (int, float)) for x in b):
            if not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in a):
                raise ValueError(f"{where}: not a list of numbers")
        elif len(a) != len(b):
            raise ValueError(f"{where}: {len(a)} items != {len(b)}")
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                _same_shape(x, y, f"{where}[{i}]")
    elif not isinstance(a, (int, float)) or isinstance(a, bool):
        raise ValueError(f"{where}: {a!r} is not a number")


def load(path, require_transcription=True):
    """Parse a k-space family file (call only after the seal check). It must have the transcription's structure and formulas; with
    require_transcription (the real sealed file) its data must equal TRANSCRIPTION exactly. Stand-ins for tests change numbers only."""
    data = yaml.safe_load(Path(path).read_text())
    _same_shape(data, TRANSCRIPTION)
    if require_transcription and data != TRANSCRIPTION:
        raise ValueError(f"{path}: data differ from the transcription in scripts/heldout_kspace.py; stop and report (CLAUDE.md rule 8)")
    return data
