"""Selections assigned to the letters of messages, spellers, and the outcomes of a typed message."""
import numpy as np
import pandas as pd
import pytest

from authorship.grid import symbol_index
from authorship.message_cells import Cells, drawn_from, exchange, halved, new_cells, typed_answers
from authorship.message_outcomes import only_real_words, word_errors, words_right
from authorship.speller_systems import halves, held_out_temperature, normalised, person_means, product, scaled


def rows(n, seed=0):
    return normalised(np.random.default_rng(seed).normal(0, 2, (n, 36)))


def test_exchange_moves_the_evidence_to_the_wanted_symbol():
    q, recorded, wanted = rows(50), np.arange(50) % 36, (np.arange(50) * 7 + 3) % 36
    moved, i = exchange(q, recorded, wanted), np.arange(50)
    assert (moved[i, wanted] == q[i, recorded]).all() and (moved[i, recorded] == q[i, wanted]).all()
    assert np.allclose(np.sort(moved, 1), np.sort(q, 1))  # nothing else changes
    assert (exchange(moved, recorded, wanted) == q).all()
    assert (exchange(np.stack([q, q]), recorded, wanted)[1] == moved).all()  # leading axes


def test_new_cells_use_the_persons_own_recordings():
    rng = np.random.default_rng(0)
    owner, recorded = np.repeat(["a", "b"], 60), np.tile(np.arange(30), 4)
    texts = ["HELLO THERE", "NO", "9 AM"]
    cells = new_cells(["a", "b"], texts, 2, owner, recorded, rng)
    assert len(cells.messages) == 4 and (owner[cells.rows] == cells.people).all()
    assert (recorded[cells.rows] == cells.row_targets).all()
    has_twin = cells.targets < 30
    assert (cells.row_targets[has_twin] == cells.targets[has_twin]).all()  # the same symbol when one was recorded
    everything = new_cells(["a"], texts, 99, owner, recorded, rng)
    assert [everything.targets[m].tolist() for m in everything.messages] == [[symbol_index(c) for c in t] for t in texts]  # all, in order


def test_least_sets_how_many_recordings_of_a_symbol_are_needed():
    rng = np.random.default_rng(1)
    owner, recorded = np.repeat("a", 5), np.array([0, 1, 1, 1, 2])
    cells = new_cells(["a"], ["A" * 200], 1, owner, recorded, rng, least=2)
    assert len(set(cells.rows)) > 1  # one recording of A is not enough, so any of the person's is drawn


def test_cells_of_some_people_keep_their_messages():
    cells = Cells(np.array(["a", "a", "b", "b", "b"]), np.arange(5), [np.array([0, 1]), np.array([2, 3, 4])], np.arange(5) + 10, np.arange(5))
    part = cells.of(["b"])
    assert part.people.tolist() == ["b"] * 3 and part.targets.tolist() == [2, 3, 4] and part.rows.tolist() == [12, 13, 14]
    assert [m.tolist() for m in part.messages] == [[0, 1, 2]] and part.message_code.tolist() == [0, 0, 0]


def test_halves_share_no_recording_and_cover_everybody():
    owner = np.array(list("aaaabbb"))
    seen = [halved(owner, np.random.default_rng(seed)) for seed in range(12)]
    assert all(h.dtype == bool and h[owner == "a"].sum() == 2 and h[owner == "b"].sum() == 1 for h in seen)
    assert len({h.tobytes() for h in seen}) > 3  # drawn at random


def test_a_person_with_one_recording_is_refused():
    with pytest.raises(ValueError, match="only"):
        halved(np.array(["a", "a", "only"]), np.random.default_rng(0))


def divided_letters(seed=0, letters=600, recordings=40):
    """Two people with recordings of eight symbols, letters of twelve symbols; which side every letter and recording is on; a quarter of the
    recordings may not stand for another symbol."""
    rng = np.random.default_rng(seed)
    owner, recorded = np.repeat(["a", "b"], recordings), rng.integers(0, 8, 2 * recordings)
    people, targets = np.repeat(["a", "b"], letters // 2), rng.integers(0, 12, letters)
    cells = Cells(people, targets, [np.arange(i, i + 10) for i in range(0, letters, 10)], np.zeros(letters, int), np.zeros(letters, int))
    side, half, movable = rng.random(letters) < 0.5, halved(owner, rng), np.arange(2 * recordings) % 4 > 0
    return cells, side, half, owner, recorded, movable, drawn_from(cells, side, half, owner, recorded, movable, rng)


def test_every_letter_comes_from_its_person_and_its_side():
    cells, side, half, owner, recorded, _, drawn = divided_letters()
    assert (owner[drawn.rows] == drawn.people).all() and (half[drawn.rows] == side).all()
    assert (recorded[drawn.rows] == drawn.row_targets).all()
    assert not set(drawn.rows[side]) & set(drawn.rows[~side])


def test_the_same_symbol_is_taken_where_the_side_has_one():
    cells, side, half, owner, recorded, _, drawn = divided_letters()
    there = np.array([((owner == p) & (half == s) & (recorded == t)).any() for p, s, t in zip(cells.people, side, cells.targets)])
    assert 0.2 < there.mean() < 1 and ((drawn.row_targets == drawn.targets) == there).all()


def test_row_column_recordings_never_stand_for_another_symbol():
    cells, _, _, _, _, movable, drawn = divided_letters()
    moved = drawn.row_targets != drawn.targets
    assert moved.any() and movable[drawn.rows[moved]].all() and not movable[drawn.rows[~moved]].all()


def test_a_side_without_a_movable_recording_is_refused():
    cells = Cells(np.array(["a"] * 4), np.array([5, 5, 5, 5]), [np.arange(4)], np.zeros(4, int), np.zeros(4, int))
    with pytest.raises(ValueError, match="a: "):
        drawn_from(cells, np.array([True, True, False, False]), np.array([True, True, False, False]), np.array(["a"] * 4), np.array([1, 2, 3, 4]), np.array([False, False, True, True]), np.random.default_rng(0))


def test_a_person_with_four_recordings_keeps_every_letter():
    """150 letters on each side, none of a recorded symbol: two recordings on each side, every one used 75 times."""
    cells = Cells(np.array(["a"] * 300), np.full(300, 9), [np.arange(300)], np.zeros(300, int), np.zeros(300, int))
    owner, recorded, side = np.array(["a"] * 4), np.arange(4), np.arange(300) < 150
    half = halved(owner, np.random.default_rng(3))
    drawn = drawn_from(cells, side, half, owner, recorded, np.ones(4, bool), np.random.default_rng(4))
    assert np.bincount(drawn.rows, minlength=4).tolist() == [75] * 4
    assert (half[drawn.rows] == side).all()


def test_people_wanted_letters_and_messages_stay():
    cells, *_, drawn = divided_letters()
    assert (drawn.people == cells.people).all() and (drawn.targets == cells.targets).all()
    assert [m.tolist() for m in drawn.messages] == [m.tolist() for m in cells.messages]


def test_answers_typed_by_a_person_with_als():
    texts = typed_answers()
    assert len(texts) > 30 and all(3 <= len(t) for t in texts)
    assert all(set(t) <= set("ABCDEFGHIJKLMNOPQRSTUVWXYZ123456789 ") and "  " not in t and t == t.strip() for t in texts)
    assert all(not any(c.isdigit() for c in t) for t in typed_answers(only_letters=True))


def test_halves_alternate_within_study():
    table = pd.DataFrame({"study": list("XXXXYYY"), "study_participant_id": ["X:1", "X:1", "X:2", "X:3", "Y:1", "Y:2", "Y:2"]})
    assert halves(table).tolist() == ["A", "A", "B", "A", "A", "B", "B"]


def test_person_means_leave_out_people_without_rows():
    groups, mask = np.array(["a", "a", "b", "c"]), np.array([True, True, True, False])
    people, mean = person_means(groups, mask)
    assert people.tolist() == ["a", "b", "c"]
    assert np.allclose(mean[:2] @ np.array([1.0, 3.0, 5.0, 7.0]), [2.0, 5.0]) and np.isnan(mean[2]).all()


def test_temperature_of_a_participant_comes_from_other_people():
    q, groups = rows(300, 3), np.repeat(np.arange(10), 30)
    targets = np.array([np.random.default_rng(i).choice(36, p=q[i]) for i in range(300)])
    before = held_out_temperature(q, targets, groups)
    assert all(np.ptp(before[groups == g]) == 0 for g in range(10))
    changed = targets.copy()
    changed[groups == 4] = (changed[groups == 4] + 5) % 36  # wrong labels for one participant
    assert np.allclose(held_out_temperature(q, changed, groups)[groups == 4], before[groups == 4])


def test_scaled_rows():
    q = rows(5)
    assert np.allclose(scaled(q, 1.0), q) and np.allclose(scaled(q, np.ones(5)), q)
    assert np.allclose(scaled(q, 2.0), np.sqrt(q) / np.sqrt(q).sum(1, keepdims=True))
    with pytest.raises(FloatingPointError):
        product(np.array([[np.inf]]), np.array([[1.0]]))


@pytest.mark.parametrize("target, output, errors, right", [
    ("I AM COLD", "I AM COLD", 0, 3),
    ("I AM COLD", "I AM GOLD", 1, 2),
    ("I AM COLD", "IXAM COLD", 2, 1),  # one word instead of two, and the right word after it
    ("I AM COLD", "I AMXCOLD", 2, 1),
    ("NO", "NO", 0, 1),
    ("NO", "N ", 1, 0),
])
def test_words(target, output, errors, right):
    assert word_errors(target, output) == errors and words_right(target, output) == right


def test_real_words():
    words = {"I", "AM", "COLD", "GOLD"}
    assert only_real_words("I AM GOLD", words) and not only_real_words("I AM QOLD", words) and not only_real_words("   ", words)
