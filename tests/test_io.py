import json

import numpy as np
import pandas as pd

from msbi import io


def test_config_hash_is_stable_and_order_independent():
    a = io.config_hash({"x": 1, "y": [1, 2], "z": {"p": 1.5}})
    assert a == io.config_hash({"z": {"p": 1.5}, "y": [1, 2], "x": 1}) and len(a) == 8
    assert a != io.config_hash({"x": 2, "y": [1, 2], "z": {"p": 1.5}})


def test_run_id_format():
    assert io.run_id("wp1", {"a": 1}, 7) == f"wp1-{io.config_hash({'a': 1})}-s7"


def test_save_and_load_run_roundtrip(tmp_path):
    cfg = {"experiment": "demo", "n": 3}
    d = io.save_run(tmp_path, "demo", cfg, seed=5, arrays={"s": np.arange(6.0).reshape(2, 3)},
                    table=pd.DataFrame({"a": [1, 2], "b": [0.5, np.nan]}), wall_time=1.5)
    assert (d / "config.yaml").exists() and (d / "meta.json").exists()
    meta = json.loads((d / "meta.json").read_text())
    for key in ["git_commit", "timestamp", "seed", "versions", "wall_time_s", "machine", "device"]:
        assert key in meta
    run = io.load_run(d)
    assert run.config == cfg and run.meta["seed"] == 5
    np.testing.assert_array_equal(run.arrays["s"], np.arange(6.0).reshape(2, 3))
    assert list(run.table.columns) == ["a", "b"]
    assert [r.name for r in io.list_runs(tmp_path, "demo")] == [d.name]


def test_is_done_requires_meta(tmp_path):
    d = tmp_path / "x"
    d.mkdir()
    assert not io.is_done(d)
    (d / "meta.json").write_text("{}")
    assert io.is_done(d)
