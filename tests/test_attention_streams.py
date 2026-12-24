"""Running text typed with attention to all, some or none of the letters."""
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from authorship.attention_streams import (DIRECTION, idle_evidence, pair_matrix, pooled_auroc, type_streams, wanted_text,  # noqa: E402
                                          windows)
from authorship.free_text import NgramContexts, TextContexts  # noqa: E402
from authorship.grid import SYMBOLS, symbol_index  # noqa: E402
from authorship.speller_systems import normalised  # noqa: E402

A, B, SPACE = symbol_index("A"), symbol_index("B"), symbol_index(" ")


class Next:
    """A language in which the symbol after the last one typed is nearly certain."""

    def start(self, shape):
        return np.zeros(shape, int)

    def advance(self, states, symbols):
        return symbols + 1

    def log_lookup(self, states):
        rows = np.full((*np.shape(states), 36), 0.001)
        np.put_along_axis(rows, (np.asarray(states) % 36)[..., None], 1 - 0.035, -1)
        return np.log2(rows)


def flat(steps, streams, letters):
    return np.full((steps, streams, letters, 36), 1 / 36)


def peaked(symbol, height=0.99):
    row = np.full(36, (1 - height) / 35)
    row[symbol] = height
    return row


def test_wanted_text_joins_messages_with_one_space_and_has_the_length_asked_for():
    text = wanted_text(["HELLO", "GOOD DAY"], 40, np.random.default_rng(0))
    assert len(text) == 40 and "  " not in text
    assert set(text.split(" ")[:-1]) <= {"HELLO", "GOOD", "DAY"}


def test_typed_text_is_the_context_of_the_next_letter():
    out = type_streams(flat(1, 2, 5), np.full((2, 5), -1), np.zeros((2, 5), int), Next(), np.ones(2))
    assert out["symbol"].tolist() == [[0, 1, 2, 3, 4]] * 2


def test_attended_evidence_is_relabelled_to_the_wanted_symbol_and_idle_evidence_is_not():
    q = np.stack([peaked(A), peaked(A)])[None, :, None]  # one letter in each of two streams, recorded for A
    out = type_streams(q, np.array([[A], [-1]]), np.full((2, 1), B), Next(), np.zeros(2))
    assert out["symbol"].tolist() == [[B], [A]]
    assert out["correct"].tolist() == [[True], [False]]


def test_a_stop_types_only_confident_letters_and_waits_for_the_wanted_one():
    unsure, sure = np.full(36, 1 / 36), peaked(A)
    q = np.array([[unsure, unsure, unsure], [unsure, sure, sure]])[:, None]  # (steps, stream, attempts, symbols)
    out = type_streams(q, np.full((1, 3), A), np.array([[B, SPACE, 5]]), Next(), np.zeros(1), stop=0.8)
    assert out["typed"].tolist() == [[False, True, True]]
    assert out["symbol"][0, 1:].tolist() == [B, SPACE]  # the first attempt typed nothing, so B is still wanted at the second
    assert out["step"].tolist() == [[1, 1, 1]]


def test_measures_are_those_of_the_ledger():
    rng = np.random.default_rng(1)
    q = rng.dirichlet(np.full(36, 0.2), (1, 3, 4))
    out = type_streams(q, np.full((3, 4), -1), np.zeros((3, 4), int), Next(), np.ones(3))
    total = np.log2(36) - out["posterior_entropy"]
    assert np.allclose(out["unique_neural"] + out["unique_model"] + out["shared"], total)
    assert np.allclose(out["neural_confidence"], q[0].max(-1))


def test_windows_pool_the_bits_before_the_ratio_and_skip_letters_not_typed():
    values = {"unique_neural": np.array([[3.0, 1.0, 9.0, 0.0]]), "unique_model": np.array([[1.0, 3.0, 9.0, 0.0]]),
              "shared": np.array([[1.0, 2.0, 9.0, 4.0]]), "typed": np.array([[True, True, False, True]])}
    found = windows(values, 2)
    assert found["ncf"].tolist() == [[0.5]] and found["shared"].tolist() == [[1.5]]  # one full window of typed letters
    every = windows(values, 2, typed_only=False)
    assert every["shared"].tolist() == [[1.5, 6.5]]


def test_auroc_reads_a_measure_in_its_everyday_direction():
    attended, idle = [np.array([0.2, 0.3])], [np.array([0.6, 0.7])]  # attended text has the lower value
    for measure, expected in (("fused_confidence", 0.0), ("posterior_entropy", 1.0)):
        assert pooled_auroc(pair_matrix(attended, idle, DIRECTION[measure])) == expected


def test_pair_matrix_gives_the_pooled_auroc_and_follows_weights():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(2)
    pos, neg = [rng.normal(0.5 + i, 1, 30) for i in range(4)], [rng.normal(0, 1, 30) for _ in range(4)]
    m = pair_matrix(pos, neg, 1)
    assert pooled_auroc(m) == pytest.approx(roc_auc_score([1] * 120 + [0] * 120, np.concatenate(pos + neg)))
    twice = roc_auc_score([1] * 60 + [0] * 60, np.concatenate([pos[0], pos[0], neg[0], neg[0]]))
    assert pooled_auroc(m, np.array([2, 0, 0, 0])) == pytest.approx(twice)


def test_a_participant_without_windows_is_left_out():
    m = pair_matrix([np.array([1.0]), np.array([])], [np.array([0.0]), np.array([0.0])], 1)
    assert pooled_auroc(m) == 1.0 and np.isnan(m[1]).all()


def test_idle_evidence_never_uses_a_flash_that_lit_the_target_and_reports_missing_participants():
    member = np.zeros((12, 36))
    member[np.arange(12), np.arange(12) % 6] = 1
    scores = np.where(member[:, 0] == 1, 50.0, 0.0)  # the target's flashes carry a response that must never appear
    selection = dict(scores=scores, member=member, onset=np.arange(12) / 10, sequence=np.repeat([0, 1], 6), target=0)
    few = dict(selection, member=np.tile(member[:1], (12, 1)))  # every flash lit the target: no pool
    rows, kept = idle_evidence({"P1": [selection], "P2": [few]}, 7, np.random.default_rng(3), "nontarget", (1, 2))
    assert rows["P1"].shape == (2, 7, 36) and np.allclose(normalised(rows["P1"]), 1 / 36)
    assert "P2" not in rows and kept == ["P1"]


def test_ngram_and_whole_text_contexts_read_the_same_typed_string():
    def score(text):
        row = np.full(36, 1.0)
        row[(len(text.rstrip(" ")) and symbol_index(text.rstrip(" ")[-1]) + 1) % 36] = 5.0
        return row / row.sum()
    rng = np.random.default_rng(4)
    q = rng.dirichlet(np.full(36, 0.3), (1, 3, 40))
    q[0, :, 5:9] = peaked(SPACE)  # several spaces in a row
    given = (q, np.full((3, 40), -1), np.zeros((3, 40), int))
    one = type_streams(*given, NgramContexts(score, 5), np.ones(3))["symbol"]
    two = type_streams(*given, TextContexts(lambda texts: np.stack([score(t) for t in texts])), np.ones(3))["symbol"]
    assert (one == two).all()


def test_with_a_single_step_the_bet_of_a_letter_is_its_shared_bits():
    q = np.random.default_rng(5).dirichlet(np.full(36, 0.2), (1, 3, 4))
    out = type_streams(q, np.full((3, 4), -1), np.zeros((3, 4), int), Next(), np.ones(3), steps=q)
    assert np.allclose(out["stepwise"], out["shared"])


def test_one_bet_per_step_keeps_its_mean_when_a_letter_stops_at_a_confident_choice():
    """Evidence without information, every value of two steps once: the mean ratio is 1 for bets and not for the ratio at the stop."""
    base = peaked(A, 0.6)
    turned = np.stack([np.roll(base, k) for k in range(36)])
    one, two = (x.reshape(-1, 36) for x in (np.repeat(turned, 36, 0), np.tile(turned, (36, 1))))
    both = one * two / (one * two).sum(-1, keepdims=True)
    given = (np.stack([one, both])[:, :, None], np.full((1296, 1), -1), np.zeros((1296, 1), int), Next(), np.full(1296, 0.4))
    out = type_streams(*given, stop=0.7, steps=np.stack([one, two])[:, :, None])
    assert 0 < out["typed"].mean() < 1 and set(np.unique(out["step"])) == {0, 1}
    assert np.exp2(out["stepwise"]).mean() == pytest.approx(1)
    assert abs(np.exp2(out["shared"]).mean() - 1) > 0.01
