"""Table S40's cross-validated AUROC under strictly nested calibration (scripts/strict_measure_comparison.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))

import measure_comparison as mc  # noqa: E402
import strict_measure_comparison as smc  # noqa: E402
from authorship.measures import SIMPLE_SET, grouped_cv_auroc, grouped_cv_predictions, grouped_folds  # noqa: E402
from run_stats import CLUSTER  # noqa: E402

N = 36


def _raw(seed: int = 5, n_participants: int = 12, per: int = 14) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    groups = np.repeat([f"S:{i:02d}" for i in range(n_participants)], per)
    targets = rng.integers(0, N, len(groups))
    neural = []
    for target in targets:
        row = rng.dirichlet(np.full(N, 0.3)) + 1.2 * np.eye(N)[target] * rng.random()
        neural.append(row / row.sum())
    return pd.DataFrame({CLUSTER: groups, "target_index": targets, "p_neural": neural,
                         "p_lm": [rng.dirichlet(np.full(N, 0.4)) for _ in groups]})


def _redraw(frame: pd.DataFrame, participants, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    out = frame.copy()
    mine = out[CLUSTER].isin(set(participants)).to_numpy()
    out.loc[mine, "target_index"] = rng.integers(0, N, int(mine.sum()))
    out.loc[mine, "p_neural"] = pd.Series([rng.dirichlet(np.full(N, 0.1)) for _ in range(int(mine.sum()))],
                                          index=out.index[mine])
    out.loc[mine, "p_lm"] = pd.Series([rng.dirichlet(np.full(N, 0.1)) for _ in range(int(mine.sum()))],
                                      index=out.index[mine])
    return out


def test_the_strict_rerun_never_takes_the_stored_name(tmp_path):
    assert smc.digest_output(None).name == "measure_comparison_strict_digest.json"
    for folder in (PROJECT / "results" / "digests", PROJECT / "output", tmp_path):
        with pytest.raises(SystemExit, match="stored digest name"):
            smc.digest_output(folder / "measure_comparison_digest.json")


def test_one_version_for_every_fold_is_the_stored_cross_validation():
    frame = smc.signal_frame(_raw(), [])
    y = frame["fused_error"].to_numpy(dtype=int)
    groups = frame[CLUSTER].to_numpy()
    folds = grouped_folds(y, groups, 5, 0)
    fold_of_row = np.empty(len(y), dtype=int)
    for k, (_, test) in enumerate(folds):
        fold_of_row[test] = k
    base = frame[list(SIMPLE_SET)].to_numpy(dtype=float)
    reference = grouped_cv_predictions(frame[list(SIMPLE_SET)], y, groups, folds=folds)
    mine = smc.fold_predictions([base] * 5, [y] * 5, fold_of_row, np.arange(len(y)))
    assert np.array_equal(mine, reference)
    result = smc.analysis([frame] * 5, fold_of_row, "fused_error", groups, 4, 1)
    assert result["cv_auroc_simple_set"]["estimate"] == grouped_cv_auroc(frame[list(SIMPLE_SET)], y, groups, 5, 0)
    extended = frame[list(SIMPLE_SET) + [smc.ADDED]]
    assert result["cv_auroc_simple_set_plus_prior_share"]["estimate"] == grouped_cv_auroc(extended, y, groups, 5, 0)


def test_a_row_is_predicted_from_its_own_folds_version():
    rng = np.random.default_rng(3)
    n = 60
    fold_of_row = np.arange(n) % 5
    y = [rng.integers(0, 2, n) for _ in range(5)]
    x = [rng.normal(size=(n, 3)) for _ in range(5)]
    rows = np.arange(n)
    pooled = smc.fold_predictions(x, y, fold_of_row, rows)
    for k in range(5):
        test, train = rows[fold_of_row == k], rows[fold_of_row != k]
        assert np.array_equal(pooled[test], smc.fit_predict(x[k][train], y[k][train], x[k][test]))


def test_redrawing_the_held_out_participants_moves_neither_training_rows_nor_the_fitted_model():
    raw = _raw()
    held = ["S:01", "S:05", "S:09"]
    before = smc.signal_frame(raw, held)
    after = smc.signal_frame(_redraw(raw, held), held)
    train = ~raw[CLUSTER].isin(held).to_numpy()
    columns = list(SIMPLE_SET) + [smc.ADDED, "fused_error", "prior_capture", "phantom_agreement"]
    for column in columns:
        assert np.array_equal(before[column].to_numpy(dtype=float)[train], after[column].to_numpy(dtype=float)[train],
                              equal_nan=True), column
    probe = np.random.default_rng(1).normal(size=(40, len(SIMPLE_SET)))
    fit = lambda frame: smc.fit_predict(frame[list(SIMPLE_SET)].to_numpy(dtype=float)[train],
                                        frame["fused_error"].to_numpy(dtype=int)[train], probe)
    assert np.array_equal(fit(before), fit(after))


def test_positive_control_a_training_participant_moves_the_fitted_model():
    raw = _raw()
    held = ["S:01", "S:05", "S:09"]
    before = smc.signal_frame(raw, held)
    after = smc.signal_frame(_redraw(raw, ["S:03"]), held)
    train = ~raw[CLUSTER].isin(held).to_numpy()
    probe = np.random.default_rng(1).normal(size=(40, len(SIMPLE_SET)))
    fit = lambda frame: smc.fit_predict(frame[list(SIMPLE_SET)].to_numpy(dtype=float)[train],
                                        frame["fused_error"].to_numpy(dtype=int)[train], probe)
    assert not np.array_equal(fit(before), fit(after))


def test_nobody_held_out_is_the_stored_signal_frame():
    from run_stats import calibrated_attribution_frame
    raw = _raw()
    stored = mc._calibrated_signal_frame(calibrated_attribution_frame(raw, group_column=CLUSTER, n_folds=5, seed=0))
    assert smc.check_equal(smc.signal_frame(raw, []), stored) < smc.POINT_TOLERANCE
