"""Forecast, without targets, of the choices a language model corrects and overturns."""
import numpy as np
import pytest

from authorship.audit import (EXPONENTS, FACE_VALUE, GRID, SHARES, Listener, counted, letter_terms, powered, read,
                              trusted)
from authorship.free_text import NgramContexts, type_messages

K = 36


# The reference: a plain version for one speller, written before this module.
def trusted_prior(p, a, m):
    r = np.exp(a * np.log(np.clip(p, 1e-12, None)))
    r /= r.sum(1, keepdims=True)
    return m * r + (1 - m) / p.shape[1]


def fit_trust(q, p):
    best = (0.0, 1.0, 0.0)
    for a in EXPONENTS:
        for m in SHARES:
            s = np.log2(p.shape[1] * (q * trusted_prior(p, a, m)).sum(1)).mean()
            if s > best[2]:
                best = (a, m, s)
    return best


def reference(q, p, w=1.0):
    a, m, bits = fit_trust(q, p)
    out = (np.log(np.clip(q, 1e-12, None)) + w * np.log(np.clip(p, 1e-12, None))).argmax(1)
    eeg = q.argmax(1)
    g = q * trusted_prior(p, a, m)
    g /= g.sum(1, keepdims=True)
    i, changed = np.arange(len(q)), out != eeg
    return dict(rescue=(g[i, out] * changed).mean(), capture=(g[i, eeg] * changed).mean(), exponent=a, share=m, bits=bits, output=out)


def rows(n, strength, rng):
    x = rng.normal(0, strength, (n, K))
    x = np.exp(x - x.max(1, keepdims=True))
    return x / x.sum(1, keepdims=True)


def drawn(r, rng):
    return (r.cumsum(1) > rng.random((len(r), 1))).argmax(1)


def evidence(target, separation, rng):
    """Calibrated EEG posteriors: equal-variance Gaussian scores, one for every symbol."""
    score = rng.normal(0, 1, (len(target), K))
    score[np.arange(len(target)), target] += separation
    logs = separation * score
    q = np.exp(logs - logs.max(1, keepdims=True))
    return q / q.sum(1, keepdims=True)


def forecast(q, p, output):
    return read(letter_terms(q, powered(np.log2(np.maximum(p, 1e-12))), output, q.argmax(1)).mean(0))


def test_grid_starts_without_trust_and_holds_the_values_of_the_idea():
    assert GRID[0] == (0.0, 1.0) and len(GRID) == 65 and GRID[FACE_VALUE] == (1.0, 1.0)
    assert EXPONENTS == (0.15, 0.3, 0.45, 0.6, 0.8, 1.0, 1.3, 1.7) and SHARES == (0.15, 0.3, 0.45, 0.6, 0.75, 0.88, 0.96, 1.0)


@pytest.mark.parametrize("weight", [0.3, 1.0, 2.0])
def test_equal_to_the_script_of_the_idea(weight):
    rng = np.random.default_rng(1)
    p = rows(400, 2.0, rng)
    q = evidence(drawn(p, rng), 1.6, rng)
    expected = reference(q, p, weight)
    found = forecast(q, p, expected["output"])
    a, m = GRID[found["position"]]
    assert (a, m) == (expected["exponent"], expected["share"])
    assert found["rescue"] == pytest.approx(expected["rescue"], abs=1e-12) and found["capture"] == pytest.approx(expected["capture"], abs=1e-12)
    assert found["shared_bits"] == pytest.approx(expected["bits"], abs=1e-12)


@pytest.mark.parametrize("weight", [0.3, 1.0, 2.0])
def test_forecast_meets_the_count_when_both_sources_are_calibrated(weight):
    rng = np.random.default_rng(2)
    p = rows(40000, 2.0, rng)
    target = drawn(p, rng)
    q = evidence(target, 1.6, rng)
    output = (np.log(q) + weight * np.log(p)).argmax(1)
    found, truth = forecast(q, p, output), counted(q, output, target)
    for i, kind in enumerate(("rescue", "capture")):
        assert abs(found[kind] - truth[:, i].mean()) < 4 * np.sqrt(truth[:, i].mean() / len(q))


def test_random_text_is_forecast_as_harm():
    rng = np.random.default_rng(3)
    p, target = rows(20000, 2.5, rng), rng.integers(0, K, 20000)
    q = evidence(target, 2.2, rng)
    output = (np.log(q) + np.log(p)).argmax(1)
    found, truth = forecast(q, p, output), counted(q, output, target).mean(0)
    a, m = GRID[found["position"]]
    assert a * m < 0.2 and found["capture"] > found["rescue"]
    assert abs(found["capture"] - truth[1]) < 4 * np.sqrt(truth[1] / 20000) and abs(found["rescue"] - truth[0]) < 4 * np.sqrt(truth[0] / 20000)


def test_flat_eeg_and_zero_probabilities_stay_finite():
    rng = np.random.default_rng(4)
    p = rows(300, 2.0, rng)
    p[:, 27:] = 0.0
    p /= p.sum(1, keepdims=True)
    q = np.full((300, K), 1 / K)
    output = (np.log(q) + np.log(np.maximum(p, 1e-12))).argmax(1)
    terms = letter_terms(q, powered(np.log2(np.maximum(p, 1e-12))), output, q.argmax(1))
    assert np.isfinite(terms).all() and np.allclose(terms[..., 0], 0, atol=1e-9)  # a flat posterior shares no bits with anything
    found = read(terms.mean(0))
    assert found["position"] == 0 and found["rescue"] == pytest.approx((output != 0).mean() / K) and found["capture"] == pytest.approx(found["rescue"])


def test_no_supported_trust_is_position_zero():
    bits = np.full((2, len(GRID)), -0.1)
    bits[:, 0] = 0.0
    bits[1, 7] = 0.2
    assert trusted(bits).tolist() == [0, 7]


def test_count_with_targets():
    q = np.full((3, K), 0.01)
    q[[0, 1, 2], [0, 1, 2]] = 0.65
    output, target = np.array([5, 5, 2]), np.array([5, 1, 2])
    assert counted(q, output, target).tolist() == [[1, 0], [0, 1], [0, 0]]


def test_a_person_without_letters_is_left_out():
    """Means over persons skip the one without letters, in every term alike."""
    from authorship.audit import over_people
    terms = np.ones((2, 3, len(GRID), 3))
    terms[:, 1] = np.nan
    terms[:, 2] = 3.0
    assert np.allclose(over_people(terms), 2.0)
    assert np.allclose(over_people(terms, np.array([1.0, 5.0, 3.0])), 2.5)


def test_listener_changes_nothing():
    rng = np.random.default_rng(6)
    table = rows(K + 1, 1.5, rng)
    make = lambda: NgramContexts(lambda text: table[0 if not text else 1 + ord(text[-1]) % K], 2)  # noqa: E731
    targets = rng.integers(0, K, 60)
    neural = np.stack([evidence(targets, s, rng) for s in (1.0, 2.0)])
    messages, people, sets = [np.arange(i, i + 12) for i in range(0, 60, 12)], np.repeat(np.arange(5), 12), np.ones((1, 60), bool)
    exponents, seen = np.array([0.4, 1.0]), []
    listener = Listener(make())
    plain = type_messages(neural, targets, messages, people, sets, make(), exponents)
    heard = type_messages(neural, targets, messages, people, sets, listener, exponents, per_letter=lambda r, v, e: seen.append((listener.rows.shape, e.shape)))
    assert np.array_equal(plain, heard) and seen[0] == ((2, 2, 5, K), (2, 2, 5)) and len(seen) == 12
