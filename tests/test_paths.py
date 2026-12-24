import os
import subprocess
import sys
from pathlib import Path

import pytest

from authorship.paths import companion_root


def test_companion_root_env_override(monkeypatch):
    monkeypatch.setenv("P3X_COMPANION", "/tmp/x")
    assert companion_root() == Path("/tmp/x")


def test_companion_root_default(monkeypatch):
    monkeypatch.delenv("P3X_COMPANION", raising=False)
    root = companion_root()
    assert root.name == "study_bigp3_als_calibration"
    assert root.parent == Path(__file__).resolve().parents[2]


REPO = Path(__file__).resolve().parents[1]

# Import one module in a clean interpreter whose sys.path has no entry for the companion
# (the drive venv carries an editable install of it), with P3X_COMPANION pointing at a
# stand-in folder, and report where bigp3_als was loaded from.
_PROBE = """
import importlib, sys
sys.path[:] = [p for p in sys.path if "study_bigp3_als_calibration" not in p]
sys.path.insert(0, {repo!r})
sys.path.insert(1, {scripts!r})
importlib.import_module({module!r})
import bigp3_als
print(bigp3_als.__file__)
"""


@pytest.mark.parametrize(
    "module",
    ["authorship.decoder", "authorship.neural_posterior", "validate_posterior", "validate_grid"],
)
def test_modules_load_the_companion_from_companion_root(module, tmp_path):
    real_companion = companion_root()
    if not (real_companion / "src" / "bigp3_als").is_dir():
        pytest.skip("companion source not available")
    stand_in = tmp_path / "companion_copy"
    stand_in.mkdir()
    (stand_in / "src").symlink_to(real_companion / "src", target_is_directory=True)
    env = {**os.environ, "P3X_COMPANION": str(stand_in)}
    code = _PROBE.format(repo=str(REPO), scripts=str(REPO / "scripts"), module=module)
    result = subprocess.run(
        [sys.executable, "-I", "-c", code], env=env, capture_output=True, text=True, timeout=300
    )
    assert result.returncode == 0, result.stderr[-2000:]
    loaded_from = Path(result.stdout.strip().splitlines()[-1])
    assert loaded_from.is_relative_to(stand_in / "src"), loaded_from
