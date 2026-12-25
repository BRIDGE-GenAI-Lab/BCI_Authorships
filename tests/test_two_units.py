"""NCF in two units (Proposition 5): one formula gives pooled NCF, the forecast of corrected minus overturned letters, and ablation."""
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from authorship import audit  # noqa: E402
from authorship.information_share import bits_moved, bits_supplied, fuse, summed_share  # noqa: E402
from authorship.two_units import in_bits, in_letters, ncf, parts  # noqa: E402


@pytest.fixture(scope="module")
def letters():
    """400 letters: EEG posteriors, priors, their product and the targets; many priors contradict the EEG."""
    rng = np.random.default_rng(11)
    q, p = (rng.dirichlet(np.full(36, 0.15), 400) + 1e-6 for _ in range(2))
    q, p = q / q.sum(1, keepdims=True), p / p.sum(1, keepdims=True)
    return q, p, fuse(q, p), rng.integers(0, 36, 400)


def _scores(unit, q, p, f):
    return unit(f), unit(q), unit(p)


def _known(targets):
    return np.eye(36)[targets]


def test_bits_with_the_outputs_own_chances_are_pooled_ncf(letters):
    q, p, f, _ = letters
    neural, model = parts(f, *_scores(in_bits, q, p, f))
    assert np.allclose(neural, bits_moved(f, q, p)[0]) and np.allclose(model, bits_moved(f, q, p)[1])
    assert ncf(neural.mean(), model.mean()) == pytest.approx(1 - summed_share(model.mean(), neural.mean()))


def test_the_known_target_gives_ablation_in_bits(letters):
    q, p, f, t = letters
    neural, model = parts(_known(t), *_scores(in_bits, q, p, f))
    assert np.allclose(neural, bits_supplied(f, q, p, t)[0]) and np.allclose(model, bits_supplied(f, q, p, t)[1])


def test_the_known_target_gives_corrected_minus_overturned_letters(letters):
    q, p, f, t = letters
    neural, model = parts(_known(t), *_scores(in_letters, q, p, f))
    corrected, overturned = audit.counted(q, f.argmax(1), t).T
    assert np.array_equal(model, corrected - overturned)
    by_the_model, lost_with_it = audit.counted(p, f.argmax(1), t).T  # the same count with the two sources exchanged
    assert np.array_equal(neural, by_the_model - lost_with_it)
    assert model.min() == -1 and model.max() == 1


@pytest.mark.parametrize("trust", [0, 5, audit.FACE_VALUE, len(audit.GRID) - 1])
def test_the_forecasts_chances_give_the_forecast(letters, trust):
    q, p, f, _ = letters
    exponent, share = audit.GRID[trust]
    raised = audit.powered(np.log2(p))
    r = np.full_like(p, 1 / 36) if trust == 0 else share * raised[:, audit.EXPONENTS.index(exponent)] + (1 - share) / 36
    _, model = parts(fuse(q, r), *_scores(in_letters, q, p, f))
    terms = audit.letter_terms(q, raised, f.argmax(1), q.argmax(1))[:, trust]
    assert np.allclose(model, terms[:, audit.RESCUE] - terms[:, audit.CAPTURE])


def test_the_outputs_own_chances_show_no_loss_in_either_unit(letters):
    """What lets the reading show a loss is the forecast's chances, not the unit alone."""
    q, p, f, t = letters
    for unit in (in_bits, in_letters):
        assert min(x.min() for x in parts(f, *_scores(unit, q, p, f))) > -1e-12
    flat = fuse(q, np.full_like(p, 1 / 36))  # no trust in the language model
    for unit in (in_bits, in_letters):
        assert parts(flat, *_scores(unit, q, p, f))[1].mean() < 0


def test_parts_that_cancel_have_no_ratio():
    assert np.isnan(ncf(1.0, -1.0)) and ncf(3.0, 1.0) == 0.75 and ncf(3.0, -1.0) == 1.5
    assert np.isnan(ncf(np.array([1.0, 0.0]), np.array([-1.0, 0.0]))).all()


def test_scores_of_one_letter():
    rows = np.array([[0.5, 0.25, 0.25], [0.1, 0.0, 0.9]])
    assert np.array_equal(in_letters(rows), [[1, 0, 0], [0, 0, 1]])
    assert in_bits(rows)[0].tolist() == [-1, -2, -2] and np.isfinite(in_bits(rows)).all()
