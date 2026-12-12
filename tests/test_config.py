"""The default run directory must be relative, not a path from the author's box."""

from __future__ import annotations

import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _run_root(env_overrides: dict) -> str:
    """Read RunConfig().root in a fresh interpreter, so the import-time default is fresh."""
    env = {key: value for key, value in os.environ.items() if key != "RSCHOLAR_RUNS_DIR"}
    env.update(env_overrides)
    result = subprocess.run(
        [sys.executable, "-c", "import rscholar.config as c; print(c.RunConfig().root)"],
        cwd=ROOT, env=env, capture_output=True, text=True, check=True,
    )
    return result.stdout.strip()


def test_default_run_root_is_relative():
    assert _run_root({}) == "runs"


def test_run_root_can_be_set_from_the_environment(tmp_path):
    custom = str(tmp_path / "custom-runs")
    assert _run_root({"RSCHOLAR_RUNS_DIR": custom}) == custom
