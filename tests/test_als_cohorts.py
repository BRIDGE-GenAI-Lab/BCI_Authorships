"""Helpers of the builder of the two further ALS cohorts."""
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("sklearn")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import build_als_cohorts as b  # noqa: E402


def test_features_are_means_of_bins_after_each_flash():
    signal = np.column_stack([np.arange(100.0), -np.arange(100.0)])
    edges = np.array([0, 4, 8])
    assert b.binned(signal, [10, 50], edges).tolist() == [[11.5, -11.5, 15.5, -15.5], [51.5, -51.5, 55.5, -55.5]]


def test_channels_are_matched_by_name():
    bins = b.BINS
    x = np.stack([np.arange(bins * 3.0)])  # one flash, three channels
    run = {"channels": ["Cz", "Pz", "Oz"], "x": x}
    picked = b.shared_channels(run, ["Oz", "Cz"]).reshape(bins, 2)
    assert picked[0].tolist() == [2.0, 0.0] and picked[1].tolist() == [5.0, 3.0]


def test_run_names():
    name = Path("sub-P3_ses-04_task-MatrixCopyPhrase_run-02_events.tsv")
    assert b.run_key(name) == ("P3", 4, "Matrix", "CopyPhrase", 2)


def test_second_cohort_layout_holds_every_symbol_once():
    cells = "".join(b.GRID)
    assert len(cells) == 36 and len(set(cells)) == 36 and len(b.KEYS) == 28
