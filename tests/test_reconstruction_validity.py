"""Tests for the calibration diagnostics and exclusion analyses (scripts/reconstruction_validity.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import reconstruction_validity as rv  # noqa: E402
from run_stats import CLUSTER  # noqa: E402


def test_ece_matches_a_hand_computation_and_closes_the_last_bin():
    confidence = np.array([0.05, 0.05, 0.95, 1.0])
    correct = np.array([0.0, 1.0, 1.0, 1.0])
    # bin 0: two selections, mean confidence .05, accuracy .5 -> gap .45 * 2/4
    # last bin (0.9-1.0, closed at 1.0): two selections, mean confidence .975, accuracy 1 -> gap .025 * 2/4
    assert rv.ece(confidence, correct) == pytest.approx(0.5 * 0.45 + 0.5 * 0.025)
    assert np.isnan(rv.ece(np.array([]), np.array([])))


def test_a_perfectly_calibrated_uniform_posterior_has_zero_ece_at_its_own_accuracy():
    confidence = np.full(10, 0.5)
    correct = np.array([1.0] * 5 + [0.0] * 5)
    assert rv.ece(confidence, correct) == pytest.approx(0.0)


def _attribution(raw, scaled, target):
    return pd.DataFrame({CLUSTER: [f"p{i % 2}" for i in range(len(target))],
                         "p_neural": list(np.asarray(raw)), "p_neural_calibrated": list(np.asarray(scaled)),
                         "target_index": target})


def test_posterior_rows_log_loss_brier_and_floor():
    raw = np.array([[0.7, 0.2, 0.1], [0.0, 1.0, 0.0]])
    scaled = raw.copy()
    out = rv.posterior_rows(_attribution(raw, scaled, [0, 0]), pd.Series(["static", "static"]))
    assert out["nll_raw"].iloc[0] == pytest.approx(-np.log(0.7))
    assert out["nll_raw"].iloc[1] == pytest.approx(-np.log(rv.PROBABILITY_FLOOR))   # probability 0 is floored
    assert out["brier_raw"].iloc[0] == pytest.approx(0.3 ** 2 + 0.2 ** 2 + 0.1 ** 2)
    assert out["brier_raw"].iloc[1] == pytest.approx(1.0 + 1.0)                      # the 0-to-2 scale
    assert out["ok_raw"].tolist() == [1, 0]
    assert out["top_changed"].tolist() == [0, 0]


def test_a_row_that_is_not_a_distribution_stops_the_run():
    raw = np.array([[0.7, 0.2, 0.2]])
    with pytest.raises(ValueError, match="valid distribution"):
        rv.posterior_rows(_attribution(raw, raw, [0]), pd.Series(["static"]))


def test_reliability_marks_sparse_bins_and_counts_every_selection():
    rows = pd.DataFrame({"conf_raw": [0.95] * 3 + [0.15] * 12, "ok_raw": [1] * 3 + [0] * 12})
    table = rv.reliability(rows, "raw")
    assert sum(b["n"] for b in table) == 15
    assert table[9]["sparse"] and not table[1]["sparse"] and table[0]["n"] == 0 and table[0]["accuracy"] is None


def test_exclusion_of_every_row_gives_no_rates():
    assert rv.exclusion_block(pd.DataFrame(columns=[CLUSTER]), 10, 1) == {"n_selections": 0}
