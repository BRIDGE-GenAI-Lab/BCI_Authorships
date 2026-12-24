"""Tests build digests from the working tree, which may hold uncommitted edits; the provenance helper
refuses to name a commit then unless this is set. It is set once for the whole session (a test that
calls ``monkeypatch.undo()`` must not take it away), and the tests of the refusal itself clear it."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from authorship import provenance  # noqa: E402

os.environ.setdefault(provenance.ALLOW_DIRTY_ENV, "1")
