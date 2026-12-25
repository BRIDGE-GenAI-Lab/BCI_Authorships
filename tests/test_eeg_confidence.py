"""EEG posteriors whose confidence follows the number of sequences, with a small flat share."""
import numpy as np
import pytest

from authorship.eeg_confidence import confident, fit_confidence

K = 36


def recorded(n, rng, slope=0.0, share=0.0, warmth=1.0):
    """Evidence of 1 to 10 sequences; the stated posterior is too cold by ``warmth`` at 1 sequence and changes with ``slope``."""
    sequences, target = rng.integers(1, 11, n), rng.integers(0, K, n)
    separation = 1.2 * np.sqrt(sequences)[:, None]
    score = rng.normal(0, 1, (n, K))
    score[np.arange(n), target] += separation[:, 0]
    lapse = rng.random(n) < share
    target = np.where(lapse, rng.integers(0, K, n), target)  # the letter was not the one that the EEG shows
    logs = separation * score * warmth * sequences[:, None] ** slope
    q = np.exp(logs - logs.max(1, keepdims=True))
    return q / q.sum(1, keepdims=True), sequences, target


def loss(q, target):
    return -np.log(q[np.arange(len(target)), target]).mean()


def test_the_three_numbers_are_found_again():
    rng = np.random.default_rng(0)
    q, sequences, target = recorded(20000, rng, slope=0.4, share=0.05, warmth=1.5)
    level, slope, share, _ = fitted = fit_confidence(q, sequences, target)
    assert slope == pytest.approx(0.4, abs=0.08) and share == pytest.approx(0.05, abs=0.01)
    better = confident(q, sequences, fitted)
    assert np.allclose(better.sum(1), 1) and (better > 0).all()
    top, right = better.max(1), better.argmax(1) == target
    for few in (sequences <= 2, sequences >= 8):
        assert abs(top[few].mean() - right[few].mean()) < 0.02
    assert loss(better, target) < loss(q, target)


def test_one_number_of_sequences_and_calibrated_rows():
    rng = np.random.default_rng(1)
    q, _, target = recorded(6000, rng)
    fitted = fit_confidence(q, np.full(6000, 3), target)
    assert np.isfinite(fitted).all() and fitted[1] == 0.0
    assert np.exp(fitted[0]) == pytest.approx(1.0, abs=0.06) and fitted[2] < 0.01
    assert np.array_equal(confident(q, np.full(6000, 3), fitted).argmax(1), q.argmax(1))


def test_rows_with_zeros_and_all_letters_right():
    q = np.full((40, K), 1e-15)
    q[:, 4] = 1.0
    fitted = fit_confidence(q / q.sum(1, keepdims=True), np.full(40, 7), np.full(40, 4))
    out = confident(q / q.sum(1, keepdims=True), np.full(40, 7), fitted)
    assert np.isfinite(out).all() and (out.argmax(1) == 4).all()
