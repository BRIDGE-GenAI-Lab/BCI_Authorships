"""The strictly nested calibrated frame of one outer fold (authorship/strict_frames.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))

from authorship.strict_frames import version_frame, version_temperatures  # noqa: E402
from run_stats import CLUSTER, calibrated_attribution_frame  # noqa: E402

N = 36
OUTCOMES = ("ncf", "fused_correct", "neural_correct", "prior_capture", "phantom_agreement")


def _cohort(seed: int = 5, n_participants: int = 10, per: int = 6) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    groups = np.repeat([f"S:{i:02d}" for i in range(n_participants)], per)
    targets = rng.integers(0, N, len(groups))
    neural = []
    for target in targets:
        row = rng.dirichlet(np.full(N, 0.3)) + 0.8 * np.eye(N)[target] * rng.random()
        neural.append(row / row.sum())
    return pd.DataFrame({CLUSTER: groups, "target_index": targets, "p_neural": neural,
                         "p_lm": [rng.dirichlet(np.full(N, 0.4)) for _ in groups]})


def _redraw(frame: pd.DataFrame, participants, seed: int = 11) -> pd.DataFrame:
    """The same frame with the named participants' labels and posteriors redrawn."""
    rng = np.random.default_rng(seed)
    out = frame.copy()
    mine = out[CLUSTER].isin(set(participants)).to_numpy()
    out.loc[mine, "target_index"] = rng.integers(0, N, int(mine.sum()))
    out.loc[mine, "p_neural"] = pd.Series([rng.dirichlet(np.full(N, 0.1)) for _ in range(int(mine.sum()))],
                                          index=out.index[mine])
    out.loc[mine, "p_lm"] = pd.Series([rng.dirichlet(np.full(N, 0.1)) for _ in range(int(mine.sum()))],
                                      index=out.index[mine])
    return out


def _same(a: pd.DataFrame, b: pd.DataFrame, rows) -> bool:
    for column in ("p_neural_calibrated", "p_lm_calibrated"):
        if not np.array_equal(np.stack(a[column].to_numpy())[rows], np.stack(b[column].to_numpy())[rows]):
            return False
    for column in ("t_neural_used", "t_lm_used") + OUTCOMES:
        if not np.array_equal(a[column].to_numpy(dtype=float)[rows], b[column].to_numpy(dtype=float)[rows],
                              equal_nan=True):
            return False
    return True


def test_nobody_held_out_is_the_stored_frame():
    frame = _cohort()
    stored = calibrated_attribution_frame(frame, group_column=CLUSTER, n_folds=5, seed=0)
    version = version_frame(frame, [])
    for column in ("p_neural_calibrated", "p_lm_calibrated"):
        assert np.abs(np.stack(stored[column].to_numpy()) - np.stack(version[column].to_numpy())).max() < 1e-12
    assert np.abs(stored["t_neural_used"].to_numpy() - version["t_neural_used"].to_numpy()).max() < 1e-12
    assert np.abs(stored["t_lm_used"].to_numpy() - version["t_lm_used"].to_numpy()).max() < 1e-12
    for column in OUTCOMES:
        assert np.array_equal(stored[column].to_numpy(dtype=float), version[column].to_numpy(dtype=float),
                              equal_nan=True), column


def test_held_out_participants_take_the_fit_of_every_training_participant():
    frame = _cohort()
    held = ["S:00", "S:03"]
    temperatures = version_temperatures(frame, held)
    train = ~frame[CLUSTER].isin(held).to_numpy()
    from authorship.calibration import fit_temperature
    for source, column in (("neural", "p_neural"), ("prior", "p_lm")):
        expected = fit_temperature(np.stack(frame[column].to_numpy())[train], frame["target_index"].to_numpy()[train])
        assert all(temperatures[source][p] == expected for p in held)
        assert all(temperatures[source][p] != expected for p in set(frame[CLUSTER]) - set(held))


def test_redrawing_the_held_out_participants_moves_no_training_row():
    frame = _cohort()
    held = ["S:01", "S:04"]
    before = version_frame(frame, held)
    after = version_frame(_redraw(frame, held), held)
    training = np.flatnonzero(~frame[CLUSTER].isin(held).to_numpy())
    assert _same(before, after, training)
    # the held-out participants' temperatures do not move either: only their own rows' posteriors and labels do
    held_rows = np.flatnonzero(frame[CLUSTER].isin(held).to_numpy())
    assert np.array_equal(before["t_neural_used"].to_numpy()[held_rows], after["t_neural_used"].to_numpy()[held_rows])
    assert np.array_equal(before["t_lm_used"].to_numpy()[held_rows], after["t_lm_used"].to_numpy()[held_rows])
    assert not _same(before, after, held_rows)


def test_positive_control_redrawing_a_training_participant_moves_training_rows():
    frame = _cohort()
    held = ["S:01", "S:04"]
    before = version_frame(frame, held)
    after = version_frame(_redraw(frame, ["S:07"]), held)
    others = np.flatnonzero(~frame[CLUSTER].isin(held + ["S:07"]).to_numpy())
    assert not _same(before, after, others)


def test_unknown_participant_is_refused():
    with pytest.raises(ValueError, match="not in the frame"):
        version_temperatures(_cohort(), ["nobody"])
