"""Outcomes of online selections read from the sequence of annotated targets."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from copy_phrase_runs import expected_selections, histories, matched_difference, read_run, series_of, tally  # noqa: E402


@pytest.mark.parametrize("targets, outcomes", [
    ("SPOTS", ["right"] * 5),  # a finished word: the last selection must have been right
    ("WR<RONG", ["right", "wrong", "right", "right", "right", "right", "right"]),
    ("S<<<<", ["wrong"] * 5),  # five wrong letters in the text end the run
    ("T_<<<<", ["wrong"] * 6),  # "<" was chosen at T and took the space before the word away; the word itself holds no space
    ("_<<<<", ["wrong"] * 5),  # a run that begins with the space before the word
    ("S_SCENE", ["wrong", "right", "right", "right", "right", "right", "right"]),  # "<" was chosen at once and took the space away
    ("QUOTA<<<A", ["right", "right", "right", "right", "wrong", "wrong", "right", "right", "right"]),
    # "<" was chosen by mistake once, either at the first E or at the last N; the limit of 10 selections ends the run
    ("BONEN<<<NE", ["right", "right", "right", None, "wrong", "wrong", "right", "right", None, None]),
])
def test_outcome_of_a_selection_is_read_from_the_next_target(targets, outcomes):
    assert read_run(list(targets))["outcome"] == outcomes


def test_a_deletion_that_is_still_due_after_another_attempt_is_unknown_only_where_it_must_be():
    found = read_run(list("S<S<<<<<<<"))["outcome"]  # stopped by the limit of 10 selections
    assert found[:3] == ["wrong", "right", "wrong"] and found[3] == "wrong" and None in found[4:]


def test_a_run_ends_with_five_wrong_letters_in_the_text_also_after_a_deletion():
    """One of six deletions was right: which one is unknown, how many is not."""
    run = read_run(list("G<<<<<<"))
    assert run["end"] == {"five wrong letters in the text"}
    assert run["counts"]["deletion"] == (6, 1, 1) and run["counts"]["letter"] == (1, 0, 0) and None in run["outcome"]


def test_right_selections_are_counted_by_run():
    """Every run adds the smallest and the largest number of right selections that its histories allow."""
    known, open_run = read_run(list("G<<<<<<")), read_run(list("AB<<<"))  # the second run stopped at the time limit
    assert open_run["counts"]["deletion"][0] == 3 and open_run["counts"]["deletion"][1] < open_run["counts"]["deletion"][2]
    n, low, high = open_run["counts"]["deletion"]
    total = tally([known, open_run], "deletion")
    assert total == {"selections": 6 + n, "right": 1 + low, "wrong": 5 + n - high, "unknown": high - low}


def test_state_of_the_text_is_known_before_every_selection():
    assert read_run(list("WR<RONG"))["state"] == ["right so far", "right so far", "first deletion", "after a deletion", "right so far", "right so far", "right so far"]
    assert read_run(list("QUOTA<<<A"))["state"][5:8] == ["first deletion", "later deletion", "later deletion"]


def test_a_sequence_that_no_history_explains_is_left_out():
    assert histories(list("AB<<CDE")) == [] and read_run(list("AB<<CDE")) is None  # two deletions cannot remove one error


def test_letters_typed_at_the_end():
    """Smallest and largest number of letters that the histories of a run allow."""
    assert read_run(list("SPOTS"))["letters"] == (5, 5) and read_run(list("S<<<<"))["letters"] == (0, 0) and read_run(list("T_<<<<"))["letters"] == (0, 0)


def test_expected_selections_per_letter():
    assert expected_selections(1.0, 0.5) == 1.0
    assert expected_selections(0.9, 0.9) == pytest.approx(1 / 0.8)  # both at the same accuracy p: 1 / (2 p - 1)
    assert np.isinf(expected_selections(0.9, 0.5))  # errors come as fast as they are removed


def test_matched_difference_compares_inside_cells():
    """(right, known) of deletions and of letters in each cell."""
    assert matched_difference([((0, 2), (2, 2)), ((2, 2), (2, 2))]) == pytest.approx(-0.5)
    assert np.isnan(matched_difference([((0, 0), (2, 2)), ((1, 1), (0, 0))]))  # no cell holds both


def test_series_are_split_at_long_gaps():
    onset = np.array([0.0, 0.2, 4.4, 4.6, 14.0, 14.2])
    letters, target = list("ABABAC"), np.array([1, 0, 1, 0, 0, 1], bool)
    assert series_of(onset, letters, target) == [("A", 1, 2), ("C", 1, 1)]  # target, distinct targets, inquiries


def test_series_are_split_by_the_pauses_of_their_own_run():
    """Runs differ in speed: the pause between series is about 2 s longer than the run's own pause between inquiries."""
    for pause in (2.8, 5.0, 6.05):
        onset, letters, marks = [], [], []
        now = 0.0
        for target, inquiries in (("A", 3), ("B", 2), ("<", 4)):
            for i in range(inquiries):
                now += pause + (2.0 if i == 0 and onset else 0.0)
                for letter in ("Q", target, "Z"):
                    now += 0.2
                    onset.append(now), letters.append(letter), marks.append(letter == target)
        assert series_of(onset, letters, np.array(marks)) == [("A", 1, 3), ("B", 1, 2), ("<", 1, 4)], pause
