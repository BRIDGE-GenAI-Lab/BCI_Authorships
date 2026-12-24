"""Table S47's intervention and residual models under strictly nested calibration (scripts/strict_ncf_intervention.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))

import ncf_intervention as ni  # noqa: E402
import strict_ncf_intervention as sni  # noqa: E402
from run_stats import CLUSTER  # noqa: E402

N = 36
N_PARTICIPANTS = 10
PER = 12


def _frames(seed: int = 7, redraw=()) -> sni.DecoderFrames:
    """A DecoderFrames over a synthetic cohort (no file is read); ``redraw`` names participants whose labels and
    posteriors are drawn again."""
    rng = np.random.default_rng(seed)
    groups = np.repeat([f"S:{i:02d}" for i in range(N_PARTICIPANTS)], PER)
    targets = rng.integers(0, N, len(groups))
    neural, prior = [], []
    for target in targets:
        row = rng.dirichlet(np.full(N, 0.3)) + 1.0 * np.eye(N)[target] * rng.random()
        neural.append(row / row.sum())
        prior.append(rng.dirichlet(np.full(N, 0.4)))
    raw = pd.DataFrame({CLUSTER: groups, "target_index": targets, "p_neural": neural, "p_lm": prior})
    other = np.random.default_rng(seed + 100)
    for i in np.flatnonzero(raw[CLUSTER].isin(set(redraw)).to_numpy()):
        raw.at[i, "target_index"] = int(other.integers(0, N))
        raw.at[i, "p_neural"] = other.dirichlet(np.full(N, 0.1))
        raw.at[i, "p_lm"] = other.dirichlet(np.full(N, 0.1))
    frames = sni.DecoderFrames.__new__(sni.DecoderFrames)
    frames.decoder = "synthetic"
    frames.raw = raw
    frames.selections = pd.DataFrame({CLUSTER: groups, "study": "S", "condition": "c"})
    frames.flash = pd.DataFrame({"sequence_index": [np.repeat(np.arange(3 + i % 4), 5) for i in range(len(groups))]})
    frames.positions = np.arange(len(groups))
    frames.candidates = [np.flatnonzero((groups == groups[i]) & (np.arange(len(groups)) != i))
                         for i in range(len(groups))]
    frames.prior_matrix = np.random.default_rng(seed + 1).dirichlet(np.full(N, 0.4), size=60)
    frames.index = np.random.default_rng(seed + 2).integers(0, 60, size=(len(groups), 6))
    frames._cache = {}
    return frames


def _numeric(frame: pd.DataFrame) -> list:
    return [c for c in frame.columns if pd.api.types.is_numeric_dtype(frame[c])]


def test_the_strict_rerun_never_takes_the_stored_name(tmp_path):
    assert sni.digest_output(None).name == "ncf_intervention_strict_digest.json"
    for folder in (PROJECT / "results" / "digests", PROJECT / "output", tmp_path):
        with pytest.raises(SystemExit, match="stored digest name"):
            sni.digest_output(folder / "ncf_intervention_digest.json")


def test_one_version_for_every_fold_is_the_stored_cross_fit():
    data = _frames().data([])
    groups = data[CLUSTER].to_numpy()
    rows = np.arange(len(data))
    covariates = ni.CONVENTIONAL
    mine = sni.strict_cross_fit(lambda held: data, groups, "delta", covariates, rows)
    stored = ni.cross_fitted_residuals(data["delta"].to_numpy(), data[list(covariates)].to_numpy(), groups)
    assert np.array_equal(mine, stored)


def test_a_fold_is_fitted_and_scored_in_its_own_version():
    frames = _frames()
    data = frames.data([])
    groups = data[CLUSTER].to_numpy()
    folds = sni.outer_folds(groups)
    rows = np.arange(len(data))
    residuals = sni.strict_cross_fit(frames.data, groups, NCF := ni.NCF, ni.CONVENTIONAL, rows)
    for _, test in folds:
        held = set(groups[test])
        version = frames.data(held)
        train = np.setdiff1d(rows, test)
        model = sni.fold_model(version, NCF, ni.CONVENTIONAL, train)
        expected = version[NCF].to_numpy()[test] - model.predict(version[list(ni.CONVENTIONAL)].to_numpy()[test])
        assert np.array_equal(residuals[test], expected)
    pooled = sni.own_fold_data(frames, groups, folds, data)
    for _, test in folds:
        version = frames.data(set(groups[test]))
        assert np.array_equal(pooled[NCF].to_numpy()[test], version[NCF].to_numpy()[test])


def test_redrawing_the_held_out_participants_moves_no_training_row_and_no_fitted_model():
    held = ["S:02", "S:06"]
    before = _frames().data(held)
    after = _frames(redraw=held).data(held)
    train = np.flatnonzero(~before[CLUSTER].isin(held).to_numpy())
    for column in _numeric(before):
        assert np.array_equal(before[column].to_numpy()[train], after[column].to_numpy()[train], equal_nan=True), column
    probe = np.random.default_rng(2).normal(size=(30, len(ni.CONVENTIONAL)))
    a = sni.fold_model(before, ni.NCF, ni.CONVENTIONAL, train)
    b = sni.fold_model(after, ni.NCF, ni.CONVENTIONAL, train)
    assert np.array_equal(a.predict(probe), b.predict(probe))
    a = sni.fold_model(before, "delta", ni.CONVENTIONAL, train)
    b = sni.fold_model(after, "delta", ni.CONVENTIONAL, train)
    assert np.array_equal(a.predict(probe), b.predict(probe))


def test_positive_control_a_training_participant_moves_training_rows_and_the_fitted_model():
    held = ["S:02", "S:06"]
    before = _frames().data(held)
    after = _frames(redraw=["S:04"]).data(held)
    train = np.flatnonzero(~before[CLUSTER].isin(held + ["S:04"]).to_numpy())
    moved = [c for c in _numeric(before)
             if not np.array_equal(before[c].to_numpy()[train], after[c].to_numpy()[train], equal_nan=True)]
    assert moved, "redrawing a training participant moved no training row"
    probe = np.random.default_rng(2).normal(size=(30, len(ni.CONVENTIONAL)))
    train_all = np.flatnonzero(~before[CLUSTER].isin(held).to_numpy())
    a = sni.fold_model(before, ni.NCF, ni.CONVENTIONAL, train_all)
    b = sni.fold_model(after, ni.NCF, ni.CONVENTIONAL, train_all)
    assert not np.array_equal(a.predict(probe), b.predict(probe))


def test_the_fixed_fold_refit_reads_each_fold_in_its_own_version():
    frames = _frames()
    data = frames.data([])
    groups = data[CLUSTER].to_numpy()
    folds = sni.outer_folds(groups)
    fold_of_row = np.empty(len(data), dtype=int)
    for k, (_, test) in enumerate(folds):
        fold_of_row[test] = k
    versions = [frames.data(set(groups[test])) for _, test in folds]
    from authorship.measures import replicate_draws
    names, draws = replicate_draws(groups, ni.N_BOOTSTRAP, ni.SEED)
    position = {name: i for i, name in enumerate(names)}
    codes = np.array([position[g] for g in groups])
    blocks = [np.flatnonzero(codes == i) for i in range(len(names))]
    x = [v[ni.NCF].to_numpy(dtype=float) for v in versions]
    y = [v["delta"].to_numpy(dtype=float) for v in versions]
    c = [v[list(ni.CONVENTIONAL)].to_numpy(dtype=float) for v in versions]
    got = sni._refit_chunk((x, y, c, fold_of_row, blocks, draws[:2]))
    for r in range(2):
        rows = np.concatenate([blocks[i] for i in draws[r]])
        fold = fold_of_row[rows]
        rx, ry = np.full(len(rows), np.nan), np.full(len(rows), np.nan)
        for k in range(5):
            te, tr = np.flatnonzero(fold == k), np.flatnonzero(fold != k)
            if not len(te):
                continue
            for values, store in ((x[k], rx), (y[k], ry)):
                model = ni.HistGradientBoostingRegressor(random_state=0)
                model.fit(c[k][rows[tr]], values[rows[tr]])
                store[te] = values[rows[te]] - model.predict(c[k][rows[te]])
        assert got[r] == ni.spearman(rx, ry)


def test_leaf_differences_pair_numeric_leaves():
    out = sni.leaf_differences({"a": {"estimate": 1.0, "n": 3, "label": "x", "seconds": 5}}, {"a": {"estimate": 1.5, "n": 3}})
    assert set(out) == {"a.estimate", "a.n"}
    assert out["a.estimate"]["strict_minus_stored"] == 0.5
