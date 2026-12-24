"""Contrasts in which only the EEG or only the language model changes."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from natural_experiments import AMOUNTS, compared, contrasts, direction, level_means, recorded, temperature_by  # noqa: E402


@pytest.fixture
def table():
    rows = []
    for person, study in (("a", "StudyN"), ("b", "StudyN"), ("c", "StudyL"), ("d", "StudyL")):
        for word, length, numeric in (("ABCDEF", 6, False), ("ABC", 3, False), ("123456", 6, True)):
            if numeric and study != "StudyL":
                continue
            for condition in (("Dry", "Wet") if study == "StudyN" else ("CB",)):
                rows += [dict(study=study, study_participant_id=person, condition=condition, phrase_is_numeric=numeric,
                              phrase_length=length, position_in_phrase=k) for k in range(length)]
    return pd.DataFrame(rows)


def test_strata_keep_every_selection_once(table):
    found = contrasts(table)
    place = found["position_in_word"]
    assert [level for level, _, _ in place] == ["1", "2", "3", "4", "5", "6"]
    rows = np.concatenate([np.flatnonzero(mask) for _, mask, _ in place])
    assert len(rows) == len(set(rows)) == ((table["phrase_length"] == 6) & ~table["phrase_is_numeric"]).sum()
    assert len({mask.sum() for _, mask, _ in place}) == 1  # the same words at every position
    dry, wet = (mask for _, mask, _ in found["electrodes"])
    assert not (dry & wet).any() and set(table["study"][dry | wet]) == {"StudyN"} and (dry | wet).sum() == (table["study"] == "StudyN").sum()
    letters, digits = (mask for _, mask, _ in found["digits"])
    assert set(table["study_participant_id"][letters]) == set(table["study_participant_id"][digits]) == {"c", "d"}
    assert digits.sum() == table["phrase_is_numeric"].sum() and not (letters & table["phrase_is_numeric"]).any()


def test_only_the_amount_of_eeg_differs_between_its_levels(table):
    levels = contrasts(table)["amount_of_eeg"]
    assert [amount for _, _, amount in levels] == list(range(len(AMOUNTS))) and all(mask.all() for _, mask, _ in levels)


def test_level_means_weigh_participants_equally():
    values, groups = np.array([[1.0, 1.0, 1.0, 5.0]]), np.array([0, 0, 0, 1])
    assert level_means(values, groups, np.ones(4, bool), 2).tolist() == [[1.0, 5.0]]
    assert np.isnan(level_means(values, groups, np.array([True, True, True, False]), 2)[0, 1])


def test_change_is_last_minus_first_level():
    first, last = np.array([[1.0, 2.0]]), np.array([[4.0, 7.0]])
    found = compared([first, np.array([[9.0, 9.0]]), last], {"bits": lambda m: m[0]}, 3)
    assert found["change"]["bits"]["estimate"] == pytest.approx(5.5 - 1.5)
    assert [level["bits"]["estimate"] for level in found["levels"]] == [1.5, 9.0, 5.5]


def test_a_participant_without_every_level_is_left_out():
    found = compared([np.array([[1.0, 100.0]]), np.array([[2.0, np.nan]])], {"bits": lambda m: m[0]}, 3)
    assert found["change"]["bits"]["estimate"] == 1.0 and found["participants"] == 1


def test_intervals_draw_only_participants_who_have_every_level():
    """With 40 of 47 participants missing, every replicate still holds the other seven."""
    rng = np.random.default_rng(0)
    first, last = np.full((1, 47), np.nan), np.full((1, 47), np.nan)
    first[0, :7], last[0, :7] = 0.0, rng.normal(size=7)
    seven = compared([first, last], {"bits": lambda m: m[0]}, 4000)["change"]["bits"]
    alone = compared([first[:, :7], last[:, :7]], {"bits": lambda m: m[0]}, 4000)["change"]["bits"]
    assert (seven["ci_low"], seven["ci_high"]) == (alone["ci_low"], alone["ci_high"])


def test_what_else_differs_between_levels_is_recorded(table):
    table = table.assign(intended_phrase=["dry" if c == "Dry" else "wet" for c in table["condition"]], n_flashes=np.where(table["condition"] == "Dry", 120, 40))
    found = recorded(table, contrasts(table)["electrodes"])
    assert found == {"flashes": {"Dry": 120.0, "Wet": 40.0}, "phrases": {"Dry": 1, "Wet": 1}, "phrases_at_every_level": 0}


def test_direction_is_same_opposite_or_flat_by_interval():
    up, down, flat = ({"ci_low": a, "ci_high": b} for a, b in ((0.1, 0.4), (-0.4, -0.1), (-0.1, 0.1)))
    assert [direction(x) for x in (up, down, flat)] == ["up", "down", "flat"]


def test_participants_who_moved_the_same_way_are_counted():
    found = compared([np.zeros((1, 4)), np.array([[1.0, 2.0, 3.0, -0.5]])], {"bits": lambda m: m[0]}, 3)
    assert found["change"]["bits"]["same_way"] == 3 and found["participants"] == 4


def test_temperature_by_condition_uses_other_participants_of_the_same_condition():
    rng = np.random.default_rng(0)
    groups, condition = np.repeat(np.arange(10), 40), np.tile(np.repeat(["Dry", "Wet"], 20), 10)
    targets = rng.integers(0, 36, 400)
    logits = rng.normal(size=(400, 36))
    logits[np.arange(400), targets] += np.where(condition == "Wet", 4.0, 0.0)  # dry evidence says nothing
    rows = np.exp(3 * logits) / np.exp(3 * logits).sum(1, keepdims=True)
    found = temperature_by(rows, targets, groups, condition)
    assert found[condition == "Dry"].min() > 2 * found[condition == "Wet"].max()
