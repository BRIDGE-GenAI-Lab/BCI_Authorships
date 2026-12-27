"""Sentences written by a model of word pieces while the EEG weighs every letter, and the ledger of the result."""
import itertools
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from authorship import sentence_repair as sr
from authorship.free_text import NgramContexts, decode_messages
from authorship.grid import SYMBOLS, symbol_index

A, B, SPACE, ONE = (symbol_index(c) for c in "AB 1")


def text_of(symbols):
    return "".join(SYMBOLS[i] for i in symbols)


class Toy:
    """Pieces with probabilities that depend on the last piece; piece 0 is the line end, piece 9 cannot be typed."""

    def __init__(self, written=("a", "b", "ab", " a", " ", "1"), seed=0):
        self.written = {i + 1: np.array([symbol_index(c) for c in w.upper()]) for i, w in enumerate(written)}
        self.line_end, self.count = 0, len(written) + 1
        rows = np.random.default_rng(seed).dirichlet(np.ones(self.count + 1), self.count)
        self.rows = {i: row for i, row in enumerate(rows)}

    def ask(self, contexts):
        ids = np.array([*range(self.count), 9])
        out = []
        for c in contexts:
            row = self.rows[c[-1] if len(c) else 0]
            order = np.argsort(-row)
            out.append((ids[order], np.log2(row[order])))
        return out

    def letters(self, token):
        return self.written.get(token)

    def exactly(self, context, token):
        return float(np.log2(self.rows[context[-1] if len(context) else 0][token]))


class Letters:
    """The 36 symbols as one-letter pieces with the probabilities of a language of ``free_text``; the line end is certain."""

    line_end = 36

    def __init__(self, score):
        self.score = score

    def ask(self, contexts):
        return [(np.arange(37), np.append(np.log2(np.maximum(self.score(text_of(c)), 1e-300)), 0.0)) for c in contexts]

    def letters(self, token):
        return np.array([token]) if token < 36 else None


def random_eeg(n, seed=0, sharp=1.5):
    rows = np.random.default_rng(seed).gumbel(size=(n, 36)) * sharp
    rows = np.exp(rows)
    return rows / rows.sum(1, keepdims=True)


def toy_score(text):
    """A language that depends on the last two letters and never writes a space first or twice."""
    rng = np.random.default_rng(sum(ord(c) * 7 ** i for i, c in enumerate(text[-2:])))
    row = rng.dirichlet(np.full(36, 0.3))
    if not text or text.endswith(" "):
        row[SPACE] = 0.0
    return row / row.sum()


def best_way(toy, text):
    """(bits, last piece) of a text cut into pieces: of two ways to write the same beginning, the more probable one goes on."""
    if not text:
        return 0.0, toy.line_end
    ways = []
    for piece, letters in toy.written.items():
        if text.endswith(text_of(letters)):
            bits, last = best_way(toy, text[:-len(letters)])
            ways.append((bits - np.log2(toy.rows[last][piece]), piece))
    return min(ways, default=(np.inf, None))


def test_equals_every_text_tried_one_by_one():
    toy, eeg = Toy(), sr.floored(random_eeg(4))
    every = {}
    for letters in itertools.product("AB 1", repeat=4):
        text = "".join(letters)
        if text.startswith(" ") or "  " in text:
            continue
        bits, last = best_way(toy, text)
        every[text] = (bits - np.log2(toy.rows[last][toy.line_end]), -sum(np.log2(eeg[i, symbol_index(c)]) for i, c in enumerate(text)))
    order = sorted(every, key=lambda t: sum(every[t]))
    found = sr.write_sentences(eeg, toy, keep=10 ** 6, branch=10 ** 6)
    assert [text_of(t) for t in found.texts] == order and len(order) > 20
    np.testing.assert_allclose(found.model_bits, [every[t][0] for t in order], atol=1e-9)
    np.testing.assert_allclose(found.eeg_bits, [every[t][1] for t in order], atol=1e-9)
    few = sr.write_sentences(eeg, toy, keep=8, branch=200)
    assert text_of(few.texts[0]) == order[0] and len(few.texts) == 8


def test_the_weight_acts_on_the_language_model():
    toy, eeg = Toy(), sr.floored(random_eeg(4))
    found = sr.write_sentences(eeg, toy, weight=0.5, keep=10 ** 6, branch=10 ** 6)
    score = 0.5 * found.model_bits + found.eeg_bits
    assert (np.diff(score) >= -1e-12).all()
    full = sr.write_sentences(eeg, toy, keep=10 ** 6, branch=10 ** 6)
    same = {text_of(t): b for t, b in zip(full.texts, full.eeg_bits)}
    assert all(same[text_of(t)] == pytest.approx(b, abs=1e-9) for t, b in zip(found.texts, found.eeg_bits))


def test_without_the_language_model_the_search_follows_the_eeg():
    """Weight 0 with one open text: at every letter the search itself has to choose by the EEG."""
    eeg = np.full((4, 36), 0.002)
    eeg[np.arange(4), [A, B, ONE, A]] = 0.93
    assert text_of(sr.write_sentences(eeg, Toy(), weight=0.0, keep=1).texts[0]) == "AB1A"


@pytest.mark.parametrize("n", [1, 2, 3])
def test_single_letters_agree_with_decode_messages(n):
    eeg = sr.floored(random_eeg(n, seed=n))
    language = NgramContexts(toy_score, 3)
    whole = decode_messages(eeg, np.zeros(n, int), [np.arange(n)], language, 1.0, keep=10 ** 6)
    found = sr.write_sentences(eeg, Letters(toy_score), keep=10 ** 6, branch=10 ** 6)
    assert (found.texts[0] == whole["text"]).all()
    ledger = sr.ledger(found, n)
    assert set(ledger) == {"neural_bits", "prior_bits", "shared_bits", "probability", "text_prior_bits"}
    for name, value in ledger.items():
        assert value == pytest.approx(whole[name][0], abs=1e-6), name  # decode_messages gives letters of probability 0 a tiny one


def test_one_letter_for_every_selection():
    for n in range(1, 13):
        found = sr.write_sentences(sr.floored(random_eeg(n, seed=n)), Toy(seed=n), keep=4)
        assert found.texts and all(len(t) == n for t in found.texts)


def test_a_digit_after_a_space_can_be_written():
    wanted = [A, SPACE, ONE]
    eeg = np.full((3, 36), 0.001)
    eeg[np.arange(3), wanted] = 1 - 0.035
    assert text_of(sr.write_sentences(sr.floored(eeg), Toy(("a", " ", "1"))).texts[0]) == "A 1"


def test_no_space_at_the_start_and_no_double_space():
    eeg = np.full((4, 36), 0.001)
    eeg[:, SPACE] = 1 - 0.035
    texts = [text_of(t) for t in sr.write_sentences(sr.floored(eeg), Toy(), keep=10 ** 6, branch=10 ** 6).texts]
    assert texts and not any(t.startswith(" ") or "  " in t for t in texts)


def test_the_floor_leaves_every_letter_possible():
    eeg = np.zeros((2, 36))
    eeg[:, B] = 1.0
    rows = sr.floored(eeg)
    np.testing.assert_allclose(rows.sum(1), 1.0)
    assert rows[0, A] == pytest.approx(0.05 / 36) and rows[0, B] == pytest.approx(0.95 + 0.05 / 36)
    toy = Toy(("a", "b"))
    toy.rows = {0: np.array([0.0005, 0.999, 1e-9, 0.0005]), 1: np.array([0.0005, 0.999, 1e-9, 0.0005]), 2: np.array([0.3, 0.3, 0.3, 0.1])}
    assert text_of(sr.write_sentences(rows, toy).texts[0]) == "AA"  # the model insists


def test_a_floor_on_the_keys_of_a_smaller_display():
    keys = np.arange(27)
    eeg = np.zeros((3, 36))
    eeg[:, 2] = 1.0
    rows = sr.floored(eeg, keys=keys)
    np.testing.assert_allclose(rows.sum(1), 1.0)
    assert (rows[:, 27:] == 0).all() and rows[0, 5] == pytest.approx(0.05 / 27)
    found = sr.write_sentences(rows, Toy(("a", "b", "1")), keep=10 ** 6, branch=10 ** 6)
    assert found.texts and all(ONE not in t for t in found.texts)  # a key that is not there is never written


def test_a_flat_language_model_has_no_shared_bits():
    flat = lambda text: np.full(36, 1 / 36)  # noqa: E731
    pieces = Letters(flat)
    eeg = sr.floored(random_eeg(2))
    eeg[:, SPACE] = 0.0  # the search never writes a space first or twice, so leave it out on both sides
    eeg /= eeg.sum(1, keepdims=True)
    assert sr.ledger(sr.write_sentences(eeg, pieces, keep=10 ** 6, branch=10 ** 6), 2)["shared_bits"] == pytest.approx(0.0, abs=1e-9)


def test_a_sentence_comes_back_without_attention():
    eeg = np.full((6, 36), 1 / 36)
    found = sr.write_sentences(eeg, Toy())
    assert len(found.texts) >= 1 and sr.ledger(found, 6)["shared_bits"] < 0


def test_a_line_end_that_is_not_listed_is_asked_for():
    class Short(Toy):
        def ask(self, contexts):
            return [(ids[ids != self.line_end], bits[ids != self.line_end]) for ids, bits in super().ask(contexts)]

    eeg = sr.floored(random_eeg(4, seed=5))
    a, b = sr.write_sentences(eeg, Toy()), sr.write_sentences(eeg, Short())
    assert [text_of(t) for t in a.texts] == [text_of(t) for t in b.texts]
    np.testing.assert_allclose(a.model_bits, b.model_bits, atol=1e-12)


def test_a_sentence_counts_with_its_more_probable_spelling():
    """The search may have put a rare word together from small pieces; the model's own way of cutting the text can be more probable."""
    found = sr.Sentences([np.array(t) for t in ((A, B), (B, A), (A, A))], np.array([10.0, 12.0, 20.0]), np.array([5.0, 4.0, 1.0]))
    own = {"AB": 11.0, "BA": 9.0, "AA": 20.0}
    now = sr.respelled(found, own.get)
    assert [text_of(t) for t in now.texts] == ["BA", "AB", "AA"]
    np.testing.assert_array_equal(now.model_bits, [9.0, 10.0, 20.0])
    np.testing.assert_array_equal(now.eeg_bits, [4.0, 5.0, 1.0])
    assert [text_of(t) for t in sr.respelled(found, own.get, weight=0.1).texts] == ["AA", "BA", "AB"]


def test_the_typed_letters_are_always_among_the_sentences():
    """The search keeps few texts open and can leave behind letters that are certain for the EEG but rare for the model, such as digits."""
    rows = sr.floored(np.eye(36)[[symbol_index(c) for c in "43 857"]])
    found = sr.Sentences([np.array([symbol_index(c) for c in "PLEASE"])], np.array([9.0]), np.array([50.0]))
    now = sr.with_typed(found, rows)
    assert [text_of(t) for t in now.texts] == ["PLEASE", "43 857"] and now.model_bits[1] == np.inf
    assert now.eeg_bits[1] == pytest.approx(-np.log2(rows.max(1)).sum())
    best = sr.respelled(now, {"PLEASE": 9.5, "43 857": 40.0}.get)
    assert [text_of(t) for t in best.texts] == ["43 857", "PLEASE"]
    np.testing.assert_allclose(best.model_bits, [40.0, 9.0])
    assert len(sr.with_typed(now, rows).texts) == 2                                         # not twice
    for text in (" 43857", "43  57"):                                                       # no sentence starts with a space or holds two in a row
        assert sr.with_typed(found, np.eye(36)[[symbol_index(c) for c in text]]) is found


def test_typed_letters_only():
    eeg = random_eeg(5)
    for accuracy in (0.8, np.linspace(0.5, 0.9, 5)):
        rows = sr.typed_letters_only(eeg, accuracy)
        np.testing.assert_allclose(rows.sum(1), 1.0)
        assert (rows.argmax(1) == eeg.argmax(1)).all()
        np.testing.assert_allclose(rows.max(1), np.broadcast_to(accuracy, 5))
        np.testing.assert_allclose(np.sort(rows, 1)[:, :35], np.repeat((1 - np.broadcast_to(accuracy, 5))[:, None] / 35, 35, 1))


@pytest.mark.parametrize("bits, shown", [([0, -3, -1], 0), ([0, 5, 7], 2), ([0, 5, 5], 1), ([0, 0, 0], 0)])
def test_most_supported(bits, shown):
    assert sr.most_supported(bits) == shown


def test_bits_without_a_language_model():
    assert sr.no_language_model_bits(30) == 0.0
    assert sr.no_language_model_bits(10, 27) == pytest.approx(10 * np.log2(36 / 27))


def test_several_texts_at_the_same_time():
    """Texts share what is known about the pieces; no text may read the table while another one enlarges it."""
    far = 9001

    class Wide(Toy):
        """Piece numbers far apart, so that enlarging the table takes a while."""

        def ask(self, contexts):
            return [(ids * far, bits) for ids, bits in super().ask([[t // far for t in c] for c in contexts])]

        def letters(self, token):
            return super().letters(token // far)

    eeg = [sr.floored(random_eeg(5, seed=k)) for k in range(8)]
    alone, before = [sr.write_sentences(q, Toy()) for q in eeg], sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        for _ in range(20):
            shared = Wide()
            with ThreadPoolExecutor(8) as pool:
                together = list(pool.map(lambda q: sr.write_sentences(q, shared), eeg))
            for a, b in zip(alone, together):
                assert [text_of(t) for t in a.texts] == [text_of(t) for t in b.texts]
                np.testing.assert_array_equal(a.model_bits, b.model_bits)
    finally:
        sys.setswitchinterval(before)
