"""Readouts of running text with and without attention."""
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "scripts"))

from authorship.grid import symbol_index  # noqa: E402
from patient_in_loop import (any_window, certificate, cut_offs, evidence_at, from_other_people, level, median_stream, passing, readable,  # noqa: E402
                             real_words, separation, single_people)


def test_attended_letters_are_nested_across_fractions():
    chance = np.random.default_rng(0).random((3, 50))
    attended, idle = np.ones((2, 3, 50, 4)), np.zeros((2, 3, 50, 4))
    recorded = np.full((3, 50), 7)
    few, some = (evidence_at(f, chance, attended, idle, recorded) for f in (0.25, 0.75))
    assert (few[0] <= some[0]).all() and set(np.unique(few[1])) == {-1, 7}
    assert evidence_at(0.0, chance, attended, idle, recorded)[0].max() == 0 and evidence_at(1.0, chance, attended, idle, recorded)[0].min() == 1
    assert ((few[0][0, :, :, 0] == 1) == (few[1] == 7)).all()


def test_real_words_counts_complete_words_of_three_letters_or_more():
    assert real_words("THE CAT XQZ A SA", {"THE", "CAT"}) == (2, 3)  # A is short, SA is cut off by the end of the text
    assert real_words("  ", {"THE"}) == (0, 0)


def test_readable_text_leaves_out_attempts_that_typed_nothing():
    symbols = [symbol_index(c) for c in "HE Y"]
    assert readable(symbols, [True, True, True, True]) == "HE Y" and readable(symbols, [True, False, True, True]) == "H Y"


def test_certificate_counts_streams_certified_within_each_number_of_letters():
    shared = np.array([[5.0, 0, 0, 0], [1.0, 1, 1, 2], [0, 0, 0, 0], [0, 0, 0, 0]])
    typed, person = np.ones((4, 4), bool), np.array([0, 0, 1, 1])
    found = certificate(shared, typed, person, (1, 4), np.array([[1, 0], [0, 1]]))
    assert found["within"]["1"]["estimate"] == pytest.approx(0.25) and found["within"]["4"]["estimate"] == pytest.approx(0.5)
    assert found["within"]["4"]["ci_high"] <= 1.0
    assert found["median_letters"] is None or found["median_letters"] >= 1


def test_separation_is_one_when_every_window_with_attention_reads_higher():
    rng = np.random.default_rng(1)
    person = np.repeat(np.arange(3), 2)

    def stream(level):
        shared = level + 0.01 * rng.normal(size=(6, 40))
        return dict(shared=shared, fused_confidence=1 - shared, posterior_entropy=shared, text_probability=-shared, neural_confidence=shared,
                    disagreement=shared, unique_neural=1 + shared, unique_model=np.ones((6, 40)), typed=np.ones((6, 40), bool))
    found = separation(stream(1.0), stream(0.0), person, (20,), np.ones((2, 3), int))
    assert found["20"]["shared"]["estimate"] == 1.0 and found["20"]["fused_confidence"]["estimate"] == 0.0
    assert found["20"]["posterior_entropy"]["estimate"] == 0.0 and found["20"]["ncf"]["estimate"] == 1.0


def test_the_sample_is_the_stream_of_median_text_probability():
    assert median_stream(np.array([[-1.0], [-5.0], [-3.0]])) == 2


def run_of(shared):
    shared = np.asarray(shared, float)
    same = {k: shared for k in ("fused_confidence", "posterior_entropy", "text_probability", "neural_confidence", "disagreement", "unique_neural")}
    return dict(same, shared=shared, unique_model=np.ones(shared.shape), typed=np.ones(shared.shape, bool))


def test_cut_offs_let_one_unattended_window_in_twenty_pass():
    shared = np.repeat(np.arange(100.0)[:, None], 20, 1)  # one window of 20 letters in each of 100 streams, values 0 to 99
    cuts = cut_offs(run_of(shared), 20)
    assert (shared[:, 0] > cuts["neural_confidence"]).mean() == pytest.approx(0.05)  # a high value reads as attended
    assert (shared[:, 0] < cuts["disagreement"]).mean() == pytest.approx(0.05)  # a low one does


def test_passing_uses_learned_cut_offs_for_simple_measures_and_none_for_shared_bits():
    person, counts = np.array([0, 1]), np.ones((2, 2), int)
    shared = np.array([[1.0] * 20, [-1.0] * 20])
    found = passing(run_of(shared), {"neural_confidence": 0.5, "disagreement": 0.0}, person, 20, counts)
    assert found["neural_confidence"]["estimate"] == 0.5 and found["disagreement"]["estimate"] == 0.5
    assert found["shared_bits_test"]["estimate"] == 0.5 and found["hedged_test"]["estimate"] == 0.5  # 20 bits pass log2(20), -20 do not


def test_a_window_passes_as_soon_as_its_running_sum_is_high_enough():
    shared = np.array([[5.0] + [-9.0] * 19])
    assert passing(run_of(shared), {}, np.array([0]), 20, np.ones((1, 1), int))["shared_bits_test"]["estimate"] == 1.0


def test_ncf_of_a_speller_adds_the_bits_of_all_participants_before_the_ratio():
    run = run_of(np.zeros((2, 4)))
    run.update(unique_neural=np.array([[3.0] * 4, [1.0] * 4]), unique_model=np.array([[1.0] * 4, [0.0] * 4]), correct=np.ones((2, 4)), symbol=np.array([[symbol_index(c) for c in "THE "]] * 2))
    found = level(run, np.array([0, 1]), np.array([[1, 1], [2, 0]]), {"THE"})["ncf"]
    assert found["estimate"] == pytest.approx(0.8)  # 4 of 5 bits, not the mean of 0.75 and 1
    assert found["ci_low"] < 0.8


def test_with_stopping_the_test_adds_one_bet_per_step():
    run = run_of(np.zeros((1, 20)))
    assert "stepwise_test" not in passing(run, {}, np.array([0]), 20, np.ones((1, 1), int))
    run["stepwise"] = np.array([[5.0] + [0.0] * 19])
    assert passing(run, {}, np.array([0]), 20, np.ones((1, 1), int))["stepwise_test"]["estimate"] == 1.0


def test_cut_offs_learned_in_other_people_are_read_one_person_at_a_time():
    """Two people read low without attention, the third always high: a cut-off from the first two lets every window of the third pass."""
    person = np.repeat(np.arange(3), 20)
    idle = run_of(np.repeat(np.concatenate([np.linspace(-2, -1, 20)] * 2 + [np.full(20, 3.0)])[:, None], 20, 1))
    attended = run_of(np.repeat(np.repeat([5.0, 2.0, 2.5], 20)[:, None], 20, 1))
    found = from_other_people(idle, attended, person, 20, np.ones((2, 3), int))
    one = found["neural_confidence"]
    assert one["highest_person"] == 1.0 and one["people_above_10_percent"] == 1
    assert one["attention"]["estimate"] == pytest.approx(2 / 3)  # the second person's attended windows fail the cut-off of 3.0 that the third person sets
    assert found["shared_bits_test"]["highest_person"] == 1.0 and found["shared_bits_test"]["attention"]["estimate"] == 1.0


def test_a_text_is_counted_once_when_any_of_its_windows_passes():
    shared = np.zeros((4, 40))
    shared[0, 0] = shared[0, 30] = shared[1, 25] = 5.0  # both windows of the first text, the second window of the second
    shared[2, 19], shared[2, 20] = 3.0, 3.0  # six bits, but never more than three in one window
    found = any_window(run_of(shared), np.array([0, 0, 1, 1]), 20, np.ones((2, 2), int))
    assert found["shared_bits_test"]["estimate"] == 0.5
    assert passing(run_of(shared), {}, np.array([0, 0, 1, 1]), 20, np.ones((2, 2), int))["shared_bits_test"]["estimate"] == pytest.approx(3 / 8)


def test_participants_are_counted_whose_mean_is_below_zero_or_whose_windows_seldom_pass():
    shared = np.array([[1.0] * 40, [-0.5] * 40, [5.0] + [-1.0] * 39])
    found = single_people(run_of(shared), np.arange(3), 20)
    assert found == {"participants": 3, "shared_bits_below_zero": 2, "under_half_of_windows_pass": 1, "lowest_shared_bits": pytest.approx((5 - 39) / 40), "highest_shared_bits": 1.0}
