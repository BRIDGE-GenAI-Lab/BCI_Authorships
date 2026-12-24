"""Evidence-matched comparison of session groups (Table S63)."""
import numpy as np
import pytest

from authorship.evidence_matching import (
    group_curves, match_groups, path_at, shorten, value_at_accuracy, explained_share)


def _path(n=6, seed=0):
    rows = np.random.default_rng(seed).random((n, 36))
    return rows / rows.sum(axis=1, keepdims=True)


def test_path_at_reads_the_requested_flash_and_stops_at_the_end():
    path = _path()
    assert np.array_equal(path_at(path, 3), path[2])
    assert np.array_equal(path_at(path, 10_000), path[-1])


def test_shortening_ignores_later_flashes():
    first, changed = _path(seed=1), _path(seed=1)
    changed[3:] = _path(seed=2)[3:]
    assert np.array_equal(shorten([first], 3), shorten([changed], 3))


def test_value_at_accuracy_interpolates_and_never_extrapolates():
    acc, val = np.array([.4, .6, .8]), np.array([.3, .2, .1])
    assert value_at_accuracy(acc, val, .5) == pytest.approx(.25)
    assert np.isnan(value_at_accuracy(acc, val, .39))
    assert np.isnan(value_at_accuracy(acc, val, .81))


def test_explained_share_limits():
    assert explained_share(.22, .03, .22) == pytest.approx(1.0)
    assert explained_share(.22, .03, .03) == pytest.approx(0.0)


def test_weights_equal_relabelled_resampling():
    values = np.array([[1.0, 2.0], [3.0, np.nan], [5.0, 6.0]])
    drawn = np.array([0, 0, 2])
    got = group_curves(values, np.bincount(drawn, minlength=3)[None, :].astype(float))[0]
    assert got == pytest.approx([np.mean([1, 1, 5]), np.mean([2, 2, 6])])


def test_missing_participant_is_left_out_not_zero():
    values = np.array([[1.0], [np.nan]])
    assert group_curves(values, np.array([[1.0, 1.0]]))[0, 0] == 1.0


def test_same_curve_in_both_groups_leaves_no_difference():
    acc = np.array([.2, .5, .9]); share = np.array([.4, .2, .05])
    out = match_groups({"accuracy": acc, "prior_share": share}, {"accuracy": .5, "prior_share": .2}, ("prior_share",))
    assert out["prior_share"]["remaining"] == pytest.approx(0.0)
    assert out["prior_share"]["explained"] == pytest.approx(1.0)
