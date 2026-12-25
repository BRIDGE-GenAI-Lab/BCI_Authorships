"""The words printed inside the figures are those of the text: corrected and overturned selections, and the target character."""
import re
import shutil
import subprocess
from pathlib import Path

import pytest

FIGURES = Path(__file__).resolve().parents[1] / "results" / "figures"
NAMES = [*(f"Figure{i}" for i in range(1, 8)), *(f"eFigure{i}" for i in range(1, 18))]
OLDER = re.compile(r"intended|phantom|\bprior captures?\b|\bcapture|rescue|override|overrid", re.I)


@pytest.mark.parametrize("name", NAMES)
def test_a_figure_uses_one_word_for_each_event(name):
    path = FIGURES / f"{name}.pdf"
    if shutil.which("pdftotext") is None or not path.exists():
        pytest.skip("pdftotext or the figure is not there")
    printed = subprocess.run(["pdftotext", "-layout", str(path), "-"], capture_output=True, text=True, check=True).stdout
    assert len(printed.split()) > 20, "the text of the figure cannot be read"
    assert not OLDER.findall(printed), name
