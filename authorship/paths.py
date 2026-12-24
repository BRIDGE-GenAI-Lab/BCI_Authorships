"""Location of the companion study (its ``src/`` package and its raw EEG cache).

The companion lives next to this repository by default. Setting ``P3X_COMPANION`` points
every module and script at another copy, which is how the remote staging layout works
(``a`` = this repository, ``c`` = companion source and data).
"""

from __future__ import annotations

import os
from pathlib import Path

COMPANION_ENV = "P3X_COMPANION"
COMPANION_DIRNAME = "study_bigp3_als_calibration"


def companion_root() -> Path:
    override = os.environ.get(COMPANION_ENV)
    if override:
        return Path(override)
    return Path(__file__).resolve().parents[2] / COMPANION_DIRNAME
