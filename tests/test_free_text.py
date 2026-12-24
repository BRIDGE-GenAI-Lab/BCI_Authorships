"""Typing and whole-message decoding: against brute force on short messages, and the n-gram against nltk."""
import itertools

import numpy as np
import pytest

from authorship import ngram_language
from authorship.free_text import MEASURES, NgramContexts, TextContexts, decode_messages, type_messages, weighted_prior
from authorship.grid import SYMBOLS, symbol_index
from authorship.information_share import (OTHER_DISTANCES, bits_moved, bits_supplied, entropy_bits, fuse, shared_bits,
                                          summed_share, three_entropy_share)
from authorship.ngram_fast import KneserNeyTable
from authorship.priors import CharNgramKNPrior, normalize_corpus

CORPUS = "THE CAT SAT ON THE MAT AND THE DOG RAN AFTER THE CAT  THEN THE CAT RAN HOME TO THE DOG " * 6


@pytest.fixture(scope="module")
def table():
    return KneserNeyTable(CORPUS, order=4)


def rows(rng, n, sharp=2.0, only=None):
    logits = rng.normal(size=(n, 36)) * sharp
    if only is not None:
        logits[:, [i for i in range(36) if i not in only]] = -60
    p = np.exp(logits - logits.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


@pytest.mark.parametrize("order", [2, 3, 4, 5])
def test_fast_table_equals_nltk_at_every_order(order):
    fast, slow = KneserNeyTable(CORPUS, order), CharNgramKNPrior(order=order, corpus_text=CORPUS)
    for context in ("", "T", "TH", "THE", "THE ", "HE C", "QZX", "A  B", "THE CAT", "9"):
        np.testing.assert_allclose(fast.prior(context), slow.prior(context), atol=1e-12)


def test_every_order_is_a_model_of_its_own_and_order_one_counts_letters(monkeypatch):
    monkeypatch.setattr(ngram_language, "load_brown_corpus", lambda: CORPUS)
    ngram_language.brown_model.cache_clear()
    try:
        language = ngram_language.NgramLanguage(models=(1, 2, 3))
        for order in (2, 3):
            own = CharNgramKNPrior(order=order, corpus_text=CORPUS)
            for text in ("", "THE", "ON THE C"):
                np.testing.assert_allclose(language.prior(text, order), own.prior(text), atol=1e-12)
                state = language.contexts(order).start(1)
                contexts = language.contexts(order)
                for letter in text:
                    state = contexts.advance(state, np.array([symbol_index(letter)]))
                np.testing.assert_allclose(contexts.lookup(state)[0], own.prior(text), atol=1e-12)
        clean = normalize_corpus(CORPUS)
        for text in ("", "THE"):
            row = language.prior(text, 1)
            assert row[symbol_index("T")] == pytest.approx(clean.count("T") / len(clean)) and row.sum() == pytest.approx(1)
            assert row[symbol_index(" ")] == pytest.approx(clean.count(" ") / len(clean))
        restricted = ngram_language.NgramLanguage(restrict=lambda row: row * 0 + 1 / 36)
        np.testing.assert_allclose(restricted.prior("THE", 3), 1 / 36)
    finally:
        ngram_language.brown_model.cache_clear()


def test_codes_read_the_same_context_as_text(table):
    language = NgramContexts(lambda s: table.prior(s), 4)
    text, state = "", language.start(1)
    for letter in "THE  CAT  ON A":
        text += letter
        state = language.advance(state, np.array([symbol_index(letter)]))
        np.testing.assert_allclose(language.lookup(state)[0], table.prior(text), atol=1e-12)


def test_moved_bits_are_the_expected_supplied_bits():
    rng = np.random.default_rng(0)
    q, p = rows(rng, 50), rows(rng, 50)
    f = fuse(q, p)
    moved = bits_moved(f, q, p)
    every = [bits_supplied(f, q, p, np.full(50, t)) for t in range(36)]
    for k in range(2):
        np.testing.assert_allclose(moved[k], sum(f[:, t] * every[t][k] for t in range(36)), atol=1e-9)


def test_share_equals_truth_when_targets_come_from_the_fused_posterior():
    rng = np.random.default_rng(1)
    q, p = rows(rng, 40000), rows(rng, 40000, 1.0)
    f = fuse(q, p)
    t = (f.cumsum(1) > rng.random((len(f), 1))).argmax(1)
    (a, u), (la, lu) = bits_moved(f, q, p), bits_supplied(f, q, p, t)
    assert abs(summed_share(u.mean(), a.mean()) - summed_share(lu.mean(), la.mean())) < 0.01
    assert abs(three_entropy_share(entropy_bits(q).mean(), entropy_bits(p).mean(), entropy_bits(f).mean()) - 0.5) < 0.5


def test_three_parts_add_up_for_every_target():
    rng = np.random.default_rng(6)
    q, p = rows(rng, 30), rows(rng, 30)
    f, shared = fuse(q, p), shared_bits(q, p)
    for t in range(36):
        neural, prior = bits_supplied(f, q, p, np.full(30, t))
        np.testing.assert_allclose(neural + shared, np.log2(36 * q[:, t]), atol=1e-6)
        np.testing.assert_allclose(prior + shared, np.log2(36 * p[:, t]), atol=1e-6)


def test_other_distances_are_zero_for_equal_rows():
    p = rows(np.random.default_rng(2), 5)
    for distance in OTHER_DISTANCES.values():
        np.testing.assert_allclose(distance(p, p), 0, atol=1e-12)
        assert (distance(p, p[::-1])[:2] > 0).all()


def slow_typing(table, q, targets, message, exponent):
    text, out = "", []
    for r in message:
        p = weighted_prior(table.prior(text)[None], exponent)[0]
        f = q[r] * p / (q[r] * p).sum()
        e = int(f.argmax())
        out.append((e, p, f))
        text += SYMBOLS[e]
    return out


def test_typing_matches_a_plain_loop(table):
    rng = np.random.default_rng(3)
    q = np.stack([rows(rng, 24), rows(rng, 24, 0.7)])
    targets = rng.integers(0, 36, 24)
    messages = [np.arange(0, 7), np.arange(7, 9), np.arange(9, 24)]
    people = np.repeat([0, 1], [9, 15])
    sets = np.stack([np.arange(24) % 2 == 0, np.ones(24, bool)])
    exponents = np.array([0.3, 1.0])
    seen = {}
    sums = type_messages(q, targets, messages, people, sets, NgramContexts(lambda s: table.prior(s), 4), exponents,
                         per_letter=lambda r, v, e: seen.update({int(i): e[:, :, j] for j, i in enumerate(r)}))
    want = np.zeros_like(sums)

    def lg(x):  # the library floors probabilities at 1e-12
        return np.log2(np.maximum(x, 1e-12))
    for s, w in itertools.product(range(2), range(2)):
        for m in messages:
            for r, (e, p, f) in zip(m, slow_typing(table, q[s], targets, m, exponents[w])):
                assert seen[r][s, w] == e
                own, t = q[s, r].argmax(), targets[r]
                value = dict(prior_bits=(f * (lg(f) - lg(q[s, r]))).sum(), neural_bits=(f * (lg(f) - lg(p))).sum(), changed=e != own,
                             fused_entropy=-(f * lg(f)).sum(), neural_entropy=-(q[s, r] * lg(q[s, r])).sum(),
                             prior_entropy=-(p * lg(p)).sum(), neural_top=q[s, r].max(), harm=own == t and e != t,
                             rescue=own != t and e == t, correct=e == t, neural_correct=own == t,
                             prior_true_bits=lg(p[t]) - lg((q[s, r] * p).sum()),
                             neural_true_bits=lg(q[s, r, t]) - lg((q[s, r] * p).sum()),
                             shared_bits=lg(36 * (q[s, r] * p).sum()), letters=1)
                for k in range(2):
                    if sets[k, r]:
                        want[s, w, k, people[r]] += [float(value[name]) for name in MEASURES]
    np.testing.assert_allclose(sums, want, atol=1e-8)


def brute_force(table, q, targets, exponent, only):
    logs = []
    texts = list(itertools.product(only, repeat=len(q)))
    for text in texts:
        context, lp = "", 0.0
        for x in text:
            lp += np.log2(weighted_prior(table.prior(context)[None], exponent)[0][x])
            context += SYMBOLS[x]
        logs.append((sum(np.log2(q[i, x]) for i, x in enumerate(text)), lp))
    logs = np.array(logs)
    joint = 2.0 ** logs.sum(1)
    z = np.log2(joint.sum())
    f = joint / joint.sum()
    best = int(joint.argmax())
    true = texts.index(tuple(targets))
    return dict(text=np.array(texts[best]), neural_bits=f @ logs[:, 0] - z, prior_bits=f @ logs[:, 1] - z,
                neural_true_bits=logs[true, 0] - z, prior_true_bits=logs[true, 1] - z, probability=f[best],
                shared_bits=z + len(q) * np.log2(36), text_prior_bits=logs[best, 1])


@pytest.mark.parametrize("kind", ["ngram", "text"])
@pytest.mark.parametrize("exponent", [1.0, 0.4])
def test_whole_message_matches_enumeration(table, kind, exponent):
    rng = np.random.default_rng(4)
    only = [symbol_index(c) for c in "THE CA"]
    q = rows(rng, 5, 1.0, only)
    targets = np.array([symbol_index(c) for c in "THE C"])
    language = NgramContexts(lambda s: table.prior(s), 4) if kind == "ngram" else TextContexts(
        lambda contexts: np.stack([table.prior(c) for c in contexts]))
    out = decode_messages(q, targets, [np.arange(5)], language, exponent, keep=8000)
    want = brute_force(table, q, targets, exponent, only)
    np.testing.assert_array_equal(out["text"], want["text"])
    for name in ("neural_bits", "prior_bits", "neural_true_bits", "prior_true_bits", "shared_bits", "probability", "text_prior_bits"):
        assert out[name][0] == pytest.approx(want[name], abs=2e-3)


def test_neural_contexts_are_scored_once(table):
    asked = []

    def score(contexts):
        asked.extend(contexts)
        return np.stack([table.prior(c) for c in contexts])

    rng = np.random.default_rng(5)
    language = TextContexts(score)
    type_messages(rows(rng, 12)[None], rng.integers(0, 36, 12), [np.arange(6), np.arange(6, 12)], np.zeros(12, int),
                  np.ones((1, 12), bool), language, np.array([0.5, 1.0]))
    texts, kept = language.scored()
    assert len(asked) == len(set(asked)) == len(texts) and set(texts) == set(asked)
    again = TextContexts(lambda contexts: pytest.fail("asked again"))
    again.add(texts, kept)
    state = again.start(1)
    for letter in texts[-1]:
        state = again.advance(state, np.array([symbol_index(letter)]))
    np.testing.assert_allclose(again.lookup(state)[0], kept[-1])
    assert sorted(again.scored()[0]) == sorted(texts)


def test_text_tree_spells_the_texts():
    rng = np.random.default_rng(8)
    language = TextContexts(lambda contexts: np.ones((len(contexts), 36)) / 36, merge=3)
    states, texts = language.start(3000), [""] * 3000
    for _ in range(6):
        symbols = rng.integers(0, 4, 3000)
        states, texts = language.advance(states, symbols), [t + SYMBOLS[x] for t, x in zip(texts, symbols)]
    assert [language.text(i) for i in states] == texts
    assert len(np.unique(states)) == len(set(texts)) and language.count > 1024  # the tree has grown
    keys = language.merge_key(states)
    assert all((keys[0] == k) == (texts[0][-3:] == t[-3:]) for k, t in zip(keys, texts))


def test_most_of_the_probability_is_enough(table):
    rng = np.random.default_rng(9)
    q = rows(rng, 60, 2.0)
    targets, messages = rng.integers(0, 36, 60), [np.arange(i, i + 12) for i in range(0, 60, 12)]
    asked = {}
    for cover in (1.0, 0.999):
        count = []
        language = TextContexts(lambda contexts: count.extend(contexts) or np.stack([table.prior(c) for c in contexts]))
        asked[cover] = (decode_messages(q, targets, messages, language, 1.0, cover=cover), len(count))
    assert asked[0.999][1] < asked[1.0][1]
    np.testing.assert_allclose(asked[0.999][0]["shared_bits"], asked[1.0][0]["shared_bits"], atol=0.3)
    assert (asked[0.999][0]["text"] == asked[1.0][0]["text"]).mean() > 0.95
