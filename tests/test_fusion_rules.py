"""Other fusion rules: what they learn, and the condition under which the divergences read the information supplied."""
import numpy as np
import pytest

from authorship.fusion_rules import RULES, fit_average, fit_weights, fused_by
from authorship.information_share import bits_moved, bits_supplied
from authorship.speller_systems import normalised

N = 36


def _sources(seed=0, size=4000):
    rng = np.random.default_rng(seed)
    q, p = rng.dirichlet(np.full(N, 0.4), size), rng.dirichlet(np.full(N, 0.7), size)
    return rng, q, p


def _drawn(rng, f):
    return (rng.random(len(f))[:, None] > f.cumsum(1)).sum(1).clip(max=N - 1)


def test_the_weights_of_a_log_linear_pool_are_recovered():
    rng, q, p = _sources()
    targets = _drawn(rng, normalised(0.6 * np.log(q) + 1.4 * np.log(p)))
    assert fit_weights(q, p, targets) == pytest.approx([0.6, 1.4], abs=0.08)


def test_at_the_fitted_weights_the_divergences_equal_the_bits_supplied():
    """Whatever made the targets, the averages agree on the data that set the weights; a wrong weight breaks this."""
    rng, q, p = _sources(1)
    targets = _drawn(rng, normalised(0.5 * np.log(q) + 0.9 * np.log(p)))
    a, b = fit_weights(q, p, targets)
    f = normalised(a * np.log(q) + b * np.log(p))
    assert [m.mean() for m in bits_moved(f, q, p)] == pytest.approx([s.mean() for s in bits_supplied(f, q, p, targets)], abs=2e-3)
    wrong = normalised(2 * np.log(q) + np.log(p))
    gap = [m.mean() - s.mean() for m, s in zip(bits_moved(wrong, q, p), bits_supplied(wrong, q, p, targets))]
    assert max(np.abs(gap)) > 0.2


def test_the_weight_of_an_average_is_recovered():
    rng, q, p = _sources(2)
    assert fit_average(q, p, _drawn(rng, 0.3 * q + 0.7 * p)) == pytest.approx(0.3, abs=0.05)


def test_every_rule_gives_distributions_and_an_unknown_one_is_refused():
    rng, q, p = _sources(3, 300)
    targets, groups = _drawn(rng, normalised(np.log(q) + np.log(p))), np.arange(300) % 10
    for rule in RULES:
        f = fused_by(rule, q, p, targets, groups)
        assert f.shape == q.shape and f.sum(1) == pytest.approx(np.ones(300)) and (f >= 0).all()
    with pytest.raises(ValueError):
        fused_by("something", q, p, targets, groups)
