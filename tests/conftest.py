import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def ref():
    """The pilot script, loaded as a module (its __main__ block does not run)."""
    spec = importlib.util.spec_from_file_location("toy_ref", ROOT / "reference" / "toy_checks_rq1_rq2_rq3.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
