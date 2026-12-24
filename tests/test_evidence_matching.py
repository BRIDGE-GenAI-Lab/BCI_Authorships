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


def test_the_unique_model_fraction_is_a_ratio_of_mean_bits_not_a_mean_of_ratios():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import evidence_matched_fidelity as e

    groups = np.array(["a", "a", "b", "b", "c", "c", "d", "d"], dtype=object)
    high, low = np.isin(groups, ["a", "b"]), np.isin(groups, ["c", "d"])
    rows = lambda accuracy, neural, model: {"accuracy": np.full(8, accuracy), "prior_share": np.full(8, 0.1), "rescue": np.zeros(8), "capture": np.zeros(8),  # noqa: E731
                                            "entropy": np.ones(8), "neural_bits": np.array(neural, float), "model_bits": np.array(model, float)}
    short = rows(0.5, [1, 1, 3, 3, 9, 9, 9, 9], [1, 1, 1, 1, 9, 9, 9, 9])          # high group: 2 neural and 1 model bits on average
    full = rows(0.9, [4, 4, 4, 4, 1, 1, 5, 5], [0, 0, 0, 0, 1, 1, 0, 0])           # low group, all flashes: 3 and 0.5
    full["accuracy"] = np.where(low, 0.5, 0.9)
    out = e.compare([short, full], full, high, low, groups, np.ones((3, 4)), np.array(["a", "b", "c", "d"], dtype=object))
    of = out["outcomes"]["model_fraction"]
    assert abs(of["matched"]["estimate"] - 1 / 3) < 1e-12 and abs(of["low"]["estimate"] - 0.5 / 3.5) < 1e-12      # the mean of ratios would be 0.375 and 0.25
    assert abs(of["remaining"]["estimate"] - (0.5 / 3.5 - 1 / 3)) < 1e-12


def test_measures_give_the_two_divergences_in_bits():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import evidence_matched_fidelity as e

    rng = np.random.default_rng(1)
    q, p = rng.dirichlet(np.ones(36), 5), rng.dirichlet(np.ones(36), 5)
    f = q * p / (q * p).sum(1, keepdims=True)
    m = e.measures(q, p, np.zeros(5, int))
    assert np.allclose(m["neural_bits"], (f * np.log2(f / p)).sum(1)) and np.allclose(m["model_bits"], (f * np.log2(f / q)).sum(1))
