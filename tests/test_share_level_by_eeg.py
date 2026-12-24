"""Gains by amount of EEG: groups of spellers, means over a group, and the check against the main digest."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import share_level_by_eeg as S  # noqa: E402

NAMES = ["swlda8|1|3", "swlda8|99|3", "logistic|1|3", "logistic|99|3"]


def curves_for(offset):
    """Four spellers on a grid of three weights; gain and loss are 10 x speller + grid position + offset."""
    grid = np.log([0.1, 0.5, 1.0])
    values = 10.0 * np.arange(4)[:, None] + np.arange(3) + offset
    return {"weight": np.exp(grid), "dial": {"fixed_weight": np.tile(grid, (4, 1))}, "harm": values + 100, "gain": values,
            "eeg_correct": np.tile(np.arange(4.0)[:, None] + offset, (1, 3))}


def test_groups_follow_the_amount_of_eeg_and_the_online_classifier():
    groups = S.groups_of(NAMES)
    assert groups["1"].tolist() == [True, False, True, False] and groups["99"].tolist() == [False, True, False, True]
    assert groups["2"].sum() == 0 and groups["all"].all()
    assert groups["online_classifier"].tolist() == [False, True, False, False]


def test_a_group_is_averaged_over_both_halves_at_the_weight_of_the_rule():
    level = np.log([0.1, 0.5, 1.0])  # aims of 1, 2 and 3% reach the first, second and third weight
    pairs = [(curves_for(0), {"usual_fusion": None, "fixed_weight": level}), (curves_for(1), {"usual_fusion": None, "fixed_weight": level})]
    groups = {k: np.tile(m, 2) for k, m in S.groups_of(NAMES).items()}
    groups = {k: groups[k] for k in ("1", "online_classifier", "all")}
    out = S.by_group(pairs, groups, ("usual_fusion", "fixed_weight"))
    assert out["online_classifier"]["usual_fusion"] == (np.mean([12, 13]), np.mean([112, 113]))  # full weight, speller 1
    assert out["online_classifier"]["fixed_weight"] == (np.mean([11, 12]), np.mean([111, 112]))  # weight at the 2% aim
    assert out["1"]["usual_fusion"][0] == np.mean([2, 22, 3, 23])
    assert out["online_classifier"]["eeg_alone"] == np.mean([1, 2])


def test_intervals_come_from_the_draws_and_differences_are_paired():
    names = (S.CURVE, "usual_fusion")
    draw = lambda x: {"all": {"eeg_alone": 0.5 + x, S.CURVE: (0.05 + x, 0.02), "usual_fusion": (0.01 + x, 0.08)}}  # noqa: E731
    out = S.with_intervals(draw(0), [draw(x) for x in np.linspace(-0.01, 0.01, 201)])["all"]
    assert set(out) == {"eeg_alone", *names}
    assert out["usual_fusion"]["gain"]["ci_low"] < 0.01 < out["usual_fusion"]["gain"]["ci_high"]
    difference = out["usual_fusion"]["gain_minus_ncf_curve"]
    assert np.allclose([difference[k] for k in ("estimate", "ci_low", "ci_high")], -0.04)  # the shared movement cancels
    assert "gain_minus_ncf_curve" not in out[S.CURVE]


def test_a_mean_that_differs_from_the_main_analysis_is_refused():
    results = {"all": {"eeg_alone": {}, "usual_fusion": {"gain": {"estimate": 0.011}}}}
    S.check_against(results, {"usual_fusion": {"2%": {"gain": {"estimate": 0.011}}}})
    with pytest.raises(ValueError, match="usual_fusion"):
        S.check_against(results, {"usual_fusion": {"2%": {"gain": {"estimate": 0.012}}}})
