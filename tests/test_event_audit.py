"""Tests for the decision classes against the archived online decision (scripts/event_audit.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import event_audit as ea  # noqa: E402
from run_stats import CLUSTER  # noqa: E402


def _frame(rows):
    return pd.DataFrame(rows, columns=[CLUSTER, "collection", "target", "neural_choice", "fused_choice", "archive"])


def test_archive_categories_partition_and_follow_their_priority():
    frame = _frame([("a", "static", 1, 1, 1, 1),    # archive right
                    ("a", "static", 1, 2, 1, 2),    # rescue; archive made the neural error
                    ("a", "static", 1, 1, 3, 3),    # capture; archive made the fused error
                    ("a", "static", 1, 2, 3, 4),    # wrong to wrong; archive made neither
                    ("a", "static", 1, 2, 2, 2)])   # unchanged wrong; archive equals both
    assert ea.archive_category(frame).tolist() == ["archive_target", "archive_neural_wrong", "archive_fused_wrong",
                                                    "archive_other_wrong", "archive_neural_wrong"]


def test_cross_tab_counts_every_selection_once_and_wrong_is_all_but_target():
    frame = _frame([("a", "static", 1, 2, 1, 2), ("a", "static", 1, 2, 1, 1), ("b", "static", 1, 1, 3, 1),
                    ("b", "static", 1, 1, 1, 1)])
    table = ea.cross_tab(frame)
    assert sum(entry["n"] for entry in table["classes"].values()) == table["n_selections"] == 4
    rescue = table["classes"]["rescue"]
    assert rescue["n"] == 2 and rescue["archive_neural_wrong"] == 1 and rescue["archive_target"] == 1
    assert rescue["archive_wrong"] == 1
    assert table["classes"]["capture"]["archive_target"] == 1


def test_missing_archive_symbol_stops_the_run():
    frame = _frame([("a", "static", 1, 1, 1, 1)])
    frame.loc[0, "archive"] = float("nan")
    with pytest.raises(ValueError, match="missing"):
        ea.archive_category(frame)
