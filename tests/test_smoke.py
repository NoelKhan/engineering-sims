"""Every sim runs headless, with no stdin, in under 60 s, with RuntimeWarnings as errors."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOMAINS = ["control", "radar", "dsp", "comms", "hpc", "power", "mechanical", "acoustics"]
SIMS = sorted(p for d in DOMAINS for p in (ROOT / d).glob("*.py"))


@pytest.fixture(scope="session")
def mpl_config(tmp_path_factory):
    """One matplotlib config dir for all runs, so the font cache is built once."""
    return os.environ.get("MPLCONFIGDIR") or str(tmp_path_factory.mktemp("mpl"))


def test_sim_count():
    assert len(SIMS) == 25


@pytest.mark.parametrize("path", SIMS, ids=lambda p: f"{p.parent.name}/{p.stem}")
def test_runs_clean(path, tmp_path, mpl_config):
    env = dict(os.environ, MPLBACKEND="Agg", MPLCONFIGDIR=mpl_config)
    proc = subprocess.run(
        [sys.executable, "-W", "error::RuntimeWarning", str(path), str(tmp_path)],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
        cwd=tmp_path,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "nan" not in proc.stdout.lower().split()
    png = tmp_path / f"{path.stem}.png"
    assert png.exists() and png.stat().st_size < 100_000


def test_committed_plots_match_sims():
    plots = {p.stem for p in (ROOT / "plots").glob("*.png")}
    assert plots == {p.stem for p in SIMS}
    assert all(p.stat().st_size < 100_000 for p in (ROOT / "plots").glob("*.png"))
