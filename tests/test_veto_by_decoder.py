"""Tests for the held-out veto of both decoders (scripts/veto_by_decoder.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import veto_by_decoder as vd  # noqa: E402
from run_stats import CLUSTER  # noqa: E402


def _frame(n_participants: int = 10, per: int = 12, helpful: bool = False) -> pd.DataFrame:
    """Reversals whose neural decision is right (veto helps) or wrong (veto hurts), margins spread over the grid."""
    rng = np.random.default_rng(5)
    rows = []
    for p in range(n_participants):
        for i in range(per):
            reversal = int(i % 2 == 0)
            margin = float(rng.choice([0.0, 0.05, 0.1, 0.2, 0.3, 0.5])) if reversal else 0.0
            neural_correct = int(helpful) if reversal else 1
            fused_correct = 1 - neural_correct if reversal else 1
            rows.append({CLUSTER: f"p{p}", "reversal": reversal, "reversal_margin": margin,
                         "neural_correct": neural_correct, "fused_correct": fused_correct})
    return pd.DataFrame(rows)


def test_when_a_veto_only_hurts_every_fold_chooses_never_and_nothing_is_replaced():
    block = vd.veto_block(_frame(helpful=False))
    assert block["threshold_per_fold"] == ["never"] * 5 and block["n_folds_choosing_never"] == 5
    assert block["n_selections_replaced_by_the_neural_decision"] == 0
    assert block["difference"]["estimate"] == pytest.approx(0.0)


def test_when_a_veto_always_helps_every_fold_chooses_the_lowest_threshold_and_gains_accuracy():
    block = vd.veto_block(_frame(helpful=True))
    assert block["threshold_per_fold"] == [0.0] * 5
    assert block["n_selections_replaced_by_the_neural_decision"] == 60
    assert block["difference"]["estimate"] > 0.2


def test_thresholds_are_named_never_not_infinity():
    assert vd._named(np.inf) == "never" and vd._named(0.3) == 0.3


def test_comparison_lists_the_paths_that_differ():
    assert vd.same_values({"a": [1, 2], "b": {"c": "never"}}, {"a": [1, 2], "b": {"c": "never"}}) == []
    assert vd.same_values({"a": [1, 2], "b": {"c": 1}}, {"a": [1, 3], "b": {"c": 1}}) == [".a[1]"]


# ------------------------------------------------------------------ strict nesting
def _raw(n_participants: int = 30, per: int = 6, seed: int = 11) -> pd.DataFrame:
    """Uncalibrated 36-way posteriors with a weak signal on the target, several participants, one row per selection."""
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_participants):
        for _ in range(per):
            target = int(rng.integers(0, 36))
            neural = rng.dirichlet(np.full(36, 0.3))
            neural[target] += 0.25 * rng.random()
            prior = rng.dirichlet(np.full(36, 0.5))
            rows.append({CLUSTER: f"p{p:02d}", "p_neural": neural / neural.sum(), "p_lm": prior, "target_index": target})
    return pd.DataFrame(rows)


def test_strict_columns_never_see_the_held_out_participants_labels():
    raw = _raw()
    people = sorted(raw[CLUSTER].unique())
    train, held = people[:24], people[24:]
    before = vd.strict_columns(raw, train)
    perturbed = raw.copy()
    mask = perturbed[CLUSTER].isin(held).to_numpy()
    perturbed.loc[mask, "target_index"] = (perturbed.loc[mask, "target_index"].to_numpy() + 7) % 36
    after = vd.strict_columns(perturbed, train)
    training_rows = ~mask
    # every training participant's columns, and the held-out participants' reversal columns, are unchanged;
    # only the held-out participants' own correctness follows their own labels
    for column in ("reversal", "reversal_margin", "neural_correct", "fused_correct"):
        assert np.array_equal(before.loc[training_rows, column].to_numpy(), after.loc[training_rows, column].to_numpy()), column
    assert np.array_equal(before["reversal"].to_numpy(), after["reversal"].to_numpy())
    assert np.allclose(before["reversal_margin"].to_numpy(), after["reversal_margin"].to_numpy(), atol=0, rtol=0)


def test_a_folds_threshold_does_not_move_when_its_participants_labels_are_redrawn():
    raw = _raw()
    fold_of = vd.veto_folds(raw[CLUSTER])
    stored = vd.strict_heldout_veto(raw)
    for k in range(5):
        members = [p for p, f in fold_of.items() if f == k]
        redrawn = raw.copy()
        mask = redrawn[CLUSTER].isin(members).to_numpy()
        redrawn.loc[mask, "target_index"] = np.random.default_rng(k).integers(0, 36, size=int(mask.sum()))
        again = vd.strict_heldout_veto(redrawn)
        mine = stored.loc[stored["fold"] == k, "veto_threshold"].iloc[0]
        assert again.loc[again["fold"] == k, "veto_threshold"].iloc[0] == mine, k


def test_every_selection_is_read_once_and_the_fold_split_is_the_stored_vetos():
    raw = _raw()
    out = vd.strict_heldout_veto(raw)
    assert out["veto_correct"].notna().all() and out["veto_threshold"].notna().all() and len(out) == len(raw)
    folds = vd.veto_folds(raw[CLUSTER])
    assert out["fold"].tolist() == [folds[p] for p in raw[CLUSTER]]


def test_positive_control_redrawing_training_labels_does_move_the_strict_columns():
    raw = _raw()
    people = sorted(raw[CLUSTER].unique())
    train = people[:24]
    before = vd.strict_columns(raw, train)
    perturbed = raw.copy()
    mask = perturbed[CLUSTER].isin(train).to_numpy()
    perturbed.loc[mask, "target_index"] = np.random.default_rng(3).integers(0, 36, size=int(mask.sum()))
    after = vd.strict_columns(perturbed, train)
    assert not np.allclose(before["reversal_margin"].to_numpy(), after["reversal_margin"].to_numpy())
