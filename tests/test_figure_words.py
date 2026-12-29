"""The words printed inside the figures are those of the text: corrected and overturned selections, and the target character."""
import re
import shutil
import subprocess
from pathlib import Path

import pytest

FIGURES = Path(__file__).resolve().parents[1] / "results" / "figures"
NAMES = [*(f"Figure{i}" for i in range(1, 7)), *(f"eFigure{i}" for i in range(1, 11))]
PRINTED = shutil.which("pdftotext")
OLDER = re.compile(r"intended|phantom|\bprior captures?\b|\bcapture|rescue|override|overrid", re.I)


def test_the_folder_holds_the_figures_of_the_paper():
    held = {kind: sorted(p.stem for p in FIGURES.glob(f"*.{kind}") if not p.name.startswith("._")) for kind in ("pdf", "png")}
    assert held == {"pdf": sorted(NAMES), "png": sorted(NAMES)}


@pytest.mark.skipif(PRINTED is None, reason="pdftotext is not there")
@pytest.mark.parametrize("name", NAMES)
def test_a_figure_uses_one_word_for_each_event(name):
    printed = subprocess.run([PRINTED, "-layout", str(FIGURES / f"{name}.pdf"), "-"], capture_output=True, text=True, check=True).stdout
    assert len(printed.split()) > 20, "the text of the figure cannot be read"
    assert not OLDER.findall(printed), name
