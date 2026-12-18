import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def sim():
    """Load a sim module by its path, e.g. sim("control/pid_step")."""

    def load(name):
        path = ROOT / f"{name}.py"
        spec = importlib.util.spec_from_file_location(name.replace("/", "_"), path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    return load
