"""Held-out pixel-space families (M7 Part B), implemented as written in the sealed configs/heldout_pixel.yaml
(SHA-256 79def62f3322f4765c8e1fa6a1ea7e299673d24a93548bbc51aa3f0ef6cefe59; opened 2026-12-29T17:08:22Z at HEAD 2200aa6).

The sealed file defines TWO separate families (not one composite chain, as the pre-opening stand-in assumed), each with an approved
interpretation block. The file says "to be implemented exactly as written in M2 (src/msbi/discrepancy.py)"; src/ is frozen at tag
m7-dev for Part B, so the implementation lives here and is wired into the driver hook (scripts/run_m7_partB.py). Both families have no
amplitude. `load` parses the sealed file (after the driver's seal check) and requires it to equal TRANSCRIPTION exactly; the operators
take their numbers from the parsed data.
"""
from pathlib import Path

import numpy as np
import yaml


TRANSCRIPTION = {
    "families": {
        "pixel_window": {"operation": "gaussian_smoothing", "sigma_pixels": 0.75},
        "sparse_artifacts": {"fraction_of_pixels": 0.005, "value_field_std": 5.0, "seed": 20261223},
    },
    "interpretation": {
        "pixel_window": [
            {"boundary": "periodic (the fields are periodic); applied to the whole field before any summary"},
            {"implementation": "multiplication by exp(-sigma_pixels^2 * |k_pix|^2 / 2) in Fourier space, k_pix in rad/pixel"},
        ],
        "sparse_artifacts": [
            {"n_pixels": "round(fraction_of_pixels * N^2), distinct positions drawn uniformly without replacement"},
            {"positions": "drawn independently for each map from numpy.random.default_rng([seed, N, map_index])"},
            {"set_to": "the pixel value is replaced (not added to) by mean + 5 * std, where mean and std (ddof = 0) are those of that map's "
                       "pixels, both computed before any artifact is inserted (this matters for lognormal fields, whose mean is 1)"},
        ],
    },
}
NAMES = tuple(TRANSCRIPTION["families"])                     # ("pixel_window", "sparse_artifacts"): two separate profiles


# Sealed text:
#   pixel_window:
#     operation: gaussian_smoothing
#     sigma_pixels: 0.75
#   interpretation / pixel_window:
#     - boundary: periodic (the fields are periodic); applied to the whole field before any summary
#     - implementation: multiplication by exp(-sigma_pixels^2 * |k_pix|^2 / 2) in Fourier space, k_pix in rad/pixel
def pixel_window(maps, sigma_pixels):
    """fft2 of the periodic map times exp(-sigma^2 |k_pix|^2 / 2), k_pix = 2 pi fftfreq(N) rad/pixel (the same operation as
    msbi.heldout.gaussian_window, which is not reused so that the transcription stands on its own)."""
    maps = np.asarray(maps, dtype=float)
    N = maps.shape[-1]
    k = 2 * np.pi * np.fft.fftfreq(N)
    w = np.exp(-sigma_pixels ** 2 * (k[:, None] ** 2 + k[None, :] ** 2) / 2)
    return np.fft.ifft2(np.fft.fft2(maps) * w).real


# Sealed text:
#   sparse_artifacts:
#     fraction_of_pixels: 0.005
#     value_field_std: 5.0        # affected pixels are set to the map mean + 5 map standard deviations
#     seed: 20261223
#   interpretation / sparse_artifacts:
#     - n_pixels: round(fraction_of_pixels * N^2), distinct positions drawn uniformly without replacement
#     - positions: drawn independently for each map from numpy.random.default_rng([seed, N, map_index])
#     - set_to: the pixel value is replaced (not added to) by mean + 5 * std, where mean and std (ddof = 0) are those of that map's
#       pixels, both computed before any artifact is inserted (this matters for lognormal fields, whose mean is 1)
def n_pixels(N, fraction_of_pixels):
    return int(round(fraction_of_pixels * N * N))


def artifact_positions(N, map_index, fraction_of_pixels, seed):
    """Flat indices of the affected pixels: Generator.choice(N^2, n_pixels, replace=False), i.e. distinct and uniform."""
    rng = np.random.default_rng([seed, N, int(map_index)])
    return rng.choice(N * N, size=n_pixels(N, fraction_of_pixels), replace=False)


def sparse_artifacts(maps, map_indices, fraction_of_pixels, value_field_std, seed):
    """maps (n, N, N); map i uses map_indices[i]."""
    x = np.array(maps, dtype=float, copy=True)
    N = x.shape[-1]
    assert len(map_indices) == len(x)
    for i in range(len(x)):
        mean, std = x[i].mean(), x[i].std(ddof=0)                # both before any artifact is inserted
        flat = x[i].reshape(-1)
        flat[artifact_positions(N, map_indices[i], fraction_of_pixels, seed)] = mean + value_field_std * std
    return x


# INTERPRETATION (mine; NOT in the sealed file; for the user to verify): what `map_index` is in this pipeline. A map is identified by
# its Gaussian seed set `tag` (simulate.run_cell's seed_tag, m7.summaries_at's tag) and its row within that set (batch index x batch
# size + position in the batch). map_index = tag * 2**32 + row is unique per map, so positions are independent across maps, including
# across seed sets (observations and templates use different tags). Maps of one realization under the same profile get the same
# positions (e.g. the amplitude copies of an amplitude-free profile, which are then identical).
ROW_BITS = 32


def map_index(tag, row):
    tag, row = int(tag), int(row)
    if tag < 0 or not 0 <= row < 2 ** ROW_BITS:
        raise ValueError(f"map_index: tag {tag} / row {row} out of range")
    return tag * 2 ** ROW_BITS + row


def apply(spec, name, maps, tag, row0):
    """The family `name` of `spec` on maps (n, N, N) whose rows are row0, row0 + 1, ... of seed set `tag`."""
    f = spec["families"][name]
    if name == "pixel_window":
        return pixel_window(maps, f["sigma_pixels"])
    if name == "sparse_artifacts":
        idx = [map_index(tag, row0 + i) for i in range(len(maps))]
        return sparse_artifacts(maps, idx, f["fraction_of_pixels"], f["value_field_std"], f["seed"])
    raise ValueError(name)


def load(path, require_transcription=True):
    """Parse a pixel family file (call only after the seal check). It must have the transcription's structure, operation and
    interpretation text; with require_transcription (the real sealed file) its data must equal TRANSCRIPTION exactly."""
    from heldout_kspace import _same_shape
    data = yaml.safe_load(Path(path).read_text())
    _same_shape(data, TRANSCRIPTION)
    if require_transcription and data != TRANSCRIPTION:
        raise ValueError(f"{path}: data differ from the transcription in scripts/heldout_pixel.py; stop and report (CLAUDE.md rule 8)")
    return data
