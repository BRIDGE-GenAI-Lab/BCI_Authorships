"""Tests for the complete decision-change table (scripts/decision_changes.py)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import decision_changes as dc  # noqa: E402
from run_stats import CLUSTER  # noqa: E402

DIGEST = Path(__file__).resolve().parents[1] / "results" / "digests" / "decision_changes_digest.json"


def _frame(rows) -> pd.DataFrame:
    """A frame from (participant, collection, target, neural, fused) tuples."""
    return pd.DataFrame(rows, columns=[CLUSTER, "collection", "target", "neural_choice", "fused_choice"])


def test_five_classes_partition_every_selection_and_match_their_definitions():
    rows = [("a", "static", 1, 1, 1),   # unchanged correct
            ("a", "static", 1, 2, 2),   # unchanged wrong
            ("a", "static", 1, 2, 1),   # rescue
            ("a", "static", 1, 1, 3),   # capture
            ("a", "static", 1, 2, 3)]   # wrong to wrong
    out = dc.class_frame(_frame(rows))
    assert out[list(dc.CLASSES)].to_numpy().tolist() == np.eye(5, dtype=int).tolist()
    assert out["changed"].tolist() == [0, 0, 1, 1, 1]
    assert out["net"].tolist() == [0, 0, 1, -1, 0]


def test_net_gain_equals_fused_minus_neural_accuracy_for_repeated_and_uneven_participants():
    rng = np.random.default_rng(3)
    rows = [(f"p{int(rng.integers(0, 6))}", "static", int(t), int(n), int(f))
            for t, n, f in rng.integers(0, 5, size=(400, 3))]
    out = dc.class_frame(_frame(rows))
    block = dc.cell_block(out, n_replicates=50, seed=1)
    point = block["net_gain_points_participant_weighted"]["estimate"]
    gap = (block["accuracy_participant_weighted_percent"]["fused"]["estimate"]
           - block["accuracy_participant_weighted_percent"]["neural"]["estimate"])
    assert point == pytest.approx(gap, abs=1e-9)
    counts = block["counts"]
    assert counts["changed"] == counts["rescue"] + counts["capture"] + counts["wrong_to_wrong"]
    assert sum(counts[name] for name in dc.CLASSES) == block["n_selections"] == 400


def test_participant_without_a_change_is_absent_from_the_conditional_share_not_zero():
    rows = [("a", "static", 1, 1, 1)] * 5 + [("b", "static", 1, 2, 3)] * 2 + [("b", "static", 1, 2, 1)]
    block = dc.cell_block(dc.class_frame(_frame(rows)), n_replicates=40, seed=1)
    share = block["share_of_changes_percent"]
    assert share["participants_with_a_change"] == 1
    # participant b changed 3 times, 2 of them wrong to wrong
    assert share["wrong_to_wrong_conditional_participant_weighted"]["estimate"] == pytest.approx(100 * 2 / 3)
    assert block["pooled_percent_of_changes"]["wrong_to_wrong"] == pytest.approx(100 * 2 / 3)


def test_no_change_at_all_gives_no_share_not_zero():
    rows = [("a", "static", 1, 1, 1), ("b", "static", 1, 2, 2)]
    block = dc.cell_block(dc.class_frame(_frame(rows)), n_replicates=20, seed=1)
    assert block["pooled_percent_of_changes"] is None
    assert block["share_of_changes_percent"]["wrong_to_wrong_pooled"]["estimate"] is None


def test_empty_collection_has_no_rates():
    block = dc.cell_block(dc.class_frame(_frame([("a", "static", 1, 1, 1)])).iloc[0:0], n_replicates=10, seed=1)
    assert block["n_selections"] == 0 and "participant_weighted_percent_of_selections" not in block


def test_missing_symbol_stops_the_run():
    frame = _frame([("a", "static", 1, 1, 1)])
    frame.loc[0, "fused_choice"] = np.nan
    with pytest.raises(ValueError, match="missing"):
        dc.class_frame(frame)


def test_identical_first_index_ties_are_one_class():
    # A tie broken by the first index upstream arrives as equal symbols; equal symbols never count as a change.
    out = dc.class_frame(_frame([("a", "static", 4, 0, 0)]))
    assert out["unchanged_wrong"].tolist() == [1] and out["changed"].tolist() == [0]


@pytest.mark.skipif(not DIGEST.exists(), reason="digest not generated in this checkout")
def test_stored_digest_partitions_and_reproduces_the_phantom_audit():
    digest = json.loads(DIGEST.read_text())
    for decoder, cells in digest["by_decoder"].items():
        for collection, cell in cells.items():
            counts = cell["counts"]
            assert sum(counts[name] for name in dc.CLASSES) == cell["n_selections"]
            assert counts["changed"] == counts["rescue"] + counts["capture"] + counts["wrong_to_wrong"]
    assert digest["checks"]["reproduces_phantom_audit_digest"]["swlda8"]["n_mismatches"] == 0
