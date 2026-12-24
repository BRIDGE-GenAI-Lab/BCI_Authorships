"""One person's own letters: who sets the weight, where it is counted, how pairs are pooled, and the check against the main digests."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import share_level_one_person as S  # noqa: E402

NAMES = (S.CURVE, "fixed_weight")


def toy_rows():
    """[speller, weight, set, participant, measure]: 2 spellers, 3 weights, sets 0 to 2, 3 participants; the value names its place."""
    rows = np.zeros((2, 3, 3, 3, 1))
    for index in np.ndindex(rows.shape[:4]):
        s, w, k, p = index
        rows[index] = 1000 * k + 100 * p + 10 * s + w
    return rows


@pytest.fixture
def simple(monkeypatch):
    """Loss and gain are read from the scored letters; the position comes from the letters that set the weight."""
    monkeypatch.setattr(S, "curves_with_features", lambda read, scored, weights: {"harm": scored[..., 0], "gain": -scored[..., 0], "set": read[0, 0, 0] // 1000})
    monkeypatch.setattr(S, "positions", lambda c, rule, learned: np.full((2, len(S.AIMS)), int(c["set"]) if rule == S.CURVE else 0))


def test_the_weight_comes_from_the_chosen_letters_and_the_loss_from_the_scored_ones(simple):
    out = S.of_each_person(toy_rows(), dict.fromkeys(NAMES), 2, NAMES, None)
    loss, gain = out[S.CURVE]
    assert loss.shape == (3, 2)  # participants, spellers
    assert loss[1].tolist() == [1000 + 100 + 2, 1000 + 100 + 10 + 2]  # set 1 is scored, at the weight that set 2 chose
    assert (gain == -loss).all() and out["fixed_weight"][0][1].tolist() == [1100, 1110]


def test_a_person_without_enough_letters_is_left_out(simple):
    rows = toy_rows()
    rows[:, :, 2, 1] = np.nan
    out = S.of_each_person(rows, dict.fromkeys(NAMES), 2, NAMES, None)
    assert np.isnan(out[S.CURVE][:, 1]).all() and np.isfinite(out[S.CURVE][:, [0, 2]]).all()
    found = S.summary([[out]], NAMES, 50, np.random.default_rng(0))
    assert found["participants"] == 2 and found["pairs"] == 4


def test_pairs_are_pooled_over_models_and_halves_and_differences_are_paired():
    def half(curve, fixed):
        return {S.CURVE: np.stack([np.array(curve), np.zeros((len(curve), 2))]), "fixed_weight": np.stack([np.array(fixed), np.ones((len(fixed), 2))])}
    one, other = half([[0.01, 0.06]], [[0.07, 0.08]]), half([[0.00, 0.05]], [[0.02, 0.09]])  # one person, two language models
    third = half([[0.06, 0.07]], [[0.01, 0.01]])  # the other half of the participants
    found = S.summary([[one, other], [third, third]], NAMES, 400, np.random.default_rng(1))
    assert found["participants"] == 2 and found["pairs"] == 8
    assert found["rules"][S.CURVE]["above_5_percent"]["estimate"] == pytest.approx((1 / 4 + 4 / 4) / 2)  # a loss of exactly 5% does not count
    assert found["rules"]["fixed_weight"]["above_5_percent"]["estimate"] == pytest.approx((3 / 4 + 0) / 2)
    difference = found["rules"]["fixed_weight"]["above_5_percent_minus_ncf_curve"]
    assert difference["estimate"] == pytest.approx((0.5 - 1.0) / 2) and difference["ci_low"] == pytest.approx(-1.0) and difference["ci_high"] == pytest.approx(0.5)
    assert found["rules"]["fixed_weight"]["gain_minus_ncf_curve"]["estimate"] == pytest.approx(1.0)
    assert "gain_minus_ncf_curve" not in found["rules"][S.CURVE]


def test_values_that_differ_from_the_main_analysis_are_refused():
    found = {"25": {"pairs": 4, "rules": {"fixed_weight": {"above_5_percent": {"estimate": 0.25}, "gain": {"estimate": 0.05}}}}}
    stored = {"25": {"fixed_weight": {"pairs": 4, "above_5_percent": {"estimate": 0.25}, "gain": 0.05}}}
    S.check_against(found, stored)
    stored["25"]["fixed_weight"]["gain"] = 0.051
    with pytest.raises(ValueError, match="fixed_weight"):
        S.check_against(found, stored)
