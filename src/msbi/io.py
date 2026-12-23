"""Run directories: results/<experiment>/<experiment>-<config hash>-s<seed>/ with config.yaml, meta.json,
arrays.npz and results.parquet. meta.json is written last, so its presence means the run finished."""
import hashlib
import json
import platform
import socket
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]


def config_hash(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:8]


def run_id(experiment, cfg, seed):
    return f"{experiment}-{config_hash(cfg)}-s{seed}"


def is_done(d):
    return (Path(d) / "meta.json").exists()


def _git():
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, cwd=ROOT).stdout.strip())
        return sha or None, dirty
    except OSError:
        return None, None


def save_run(root, experiment, cfg, seed, arrays=None, table=None, wall_time=None, device="cpu", extra_meta=None):
    d = Path(root) / experiment / run_id(experiment, cfg, seed)
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=True))
    if arrays:
        np.savez_compressed(d / "arrays.npz", **arrays)
    if table is not None:
        table.to_parquet(d / "results.parquet")
    sha, dirty = _git()
    meta = {
        "run_id": d.name, "git_commit": sha, "git_dirty": dirty, "timestamp": datetime.now(timezone.utc).isoformat(),
        "seed": seed, "wall_time_s": wall_time, "device": device,
        "versions": {p: version(p) for p in ["numpy", "scipy", "pandas", "pyarrow"]},
        "machine": {"platform": platform.platform(), "machine": platform.machine(), "host": socket.gethostname(),
                    "python": platform.python_version()},
        **(extra_meta or {}),
    }
    (d / "meta.json").write_text(json.dumps(meta, indent=2))
    return d


@dataclass
class Run:
    dir: Path
    config: dict
    meta: dict
    arrays: dict
    table: pd.DataFrame | None


def load_run(path, root=ROOT / "results"):
    d = Path(path)
    if not d.is_dir():
        hits = list(Path(root).glob(f"*/{path}"))
        if not hits:
            raise FileNotFoundError(path)
        d = hits[0]
    arrays = dict(np.load(d / "arrays.npz")) if (d / "arrays.npz").exists() else {}
    table = pd.read_parquet(d / "results.parquet") if (d / "results.parquet").exists() else None
    return Run(d, yaml.safe_load((d / "config.yaml").read_text()), json.loads((d / "meta.json").read_text()), arrays, table)


def list_runs(root, experiment=None):
    base = Path(root)
    dirs = sorted(base.glob(f"{experiment or '*'}/*"))
    return [d for d in dirs if d.is_dir() and is_done(d)]
